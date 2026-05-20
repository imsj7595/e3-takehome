"""Weight loading and decode API for Qwen3-TTS talker (megakernel-backed).

Sibling of model.py. Same transformer backbone (Qwen3-0.6B shapes), different
I/O surface:
  - input  : codec_embedding (3072, 1024)  — audio-token vocab
  - output : codec_head      (3072, 1024)  — UNTIED from the embedding
  - layers : 28x Qwen3 layers under `talker.model.layers.*`
Text-side projection (used only in prefill) is intentionally NOT loaded here;
prefill is handled outside the decode hot path.
"""
import math
import os
import struct
import torch
from safetensors.torch import load_file

# Talker dims — match Qwen3-0.6B exactly except for vocab.
NUM_LAYERS = 28
NUM_KV_HEADS = 8
HEAD_DIM = 128
HIDDEN_SIZE = 1024
INTERMEDIATE_SIZE = 3072
Q_SIZE = 16 * HEAD_DIM
KV_SIZE = NUM_KV_HEADS * HEAD_DIM
MAX_SEQ_LEN = 2048
VOCAB_SIZE = 3072  # audio-token vocab

# Force the megakernel build to use sensible LM head parallelism for 3072 vocab.
# Set BEFORE importing the build module so the -D flag is included.
os.environ.setdefault("LDG_LM_NUM_BLOCKS", "16")

from qwen_megakernel.build import get_extension  # triggers JIT build with env above

_ = get_extension()  # ensure ops are registered
_decode = torch.ops.qwen_megakernel_C.decode


def _load_state(model_dir: str) -> dict:
    state = {}
    for fn in sorted(os.listdir(model_dir)):
        if fn.endswith(".safetensors"):
            state.update(load_file(os.path.join(model_dir, fn)))
    return state


def load_weights(model_dir: str = "/workspace/models/qwen3-tts", verbose: bool = True):
    if verbose:
        print(f"Loading Qwen3-TTS talker from {model_dir}...")
    state = _load_state(model_dir)

    def cuda_bf16(t):
        return t.to(device="cuda", dtype=torch.bfloat16).contiguous()

    # RoPE tables (Qwen3 rope_theta=1e6, 1D RoPE — see architecture_notes §3.3).
    inv_freq = 1.0 / (
        1_000_000.0 ** (torch.arange(0, HEAD_DIM, 2, dtype=torch.float32) / HEAD_DIM)
    )
    positions = torch.arange(MAX_SEQ_LEN, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)
    cos_table = cuda_bf16(torch.cos(freqs).repeat(1, 2))
    sin_table = cuda_bf16(torch.sin(freqs).repeat(1, 2))

    # 11 tensors per layer (same packing as Qwen3-0.6B).
    layer_weights = []
    for i in range(NUM_LAYERS):
        p = f"talker.model.layers.{i}."
        layer_weights.extend([
            cuda_bf16(state[p + "input_layernorm.weight"]),
            cuda_bf16(state[p + "self_attn.q_proj.weight"]),
            cuda_bf16(state[p + "self_attn.k_proj.weight"]),
            cuda_bf16(state[p + "self_attn.v_proj.weight"]),
            cuda_bf16(state[p + "self_attn.q_norm.weight"]),
            cuda_bf16(state[p + "self_attn.k_norm.weight"]),
            cuda_bf16(state[p + "self_attn.o_proj.weight"]),
            cuda_bf16(state[p + "post_attention_layernorm.weight"]),
            cuda_bf16(state[p + "mlp.gate_proj.weight"]),
            cuda_bf16(state[p + "mlp.up_proj.weight"]),
            cuda_bf16(state[p + "mlp.down_proj.weight"]),
        ])

    # KEY DIFFERENCE: untied embedding vs head.
    embed_weight = cuda_bf16(state["talker.model.codec_embedding.weight"])
    lm_head_weight = cuda_bf16(state["talker.codec_head.weight"])
    final_norm_weight = cuda_bf16(state["talker.model.norm.weight"])

    return dict(
        embed_weight=embed_weight,
        layer_weights=layer_weights,
        final_norm_weight=final_norm_weight,
        lm_head_weight=lm_head_weight,
        cos_table=cos_table,
        sin_table=sin_table,
    )


def _pack_layer_weights(layer_weights):
    ptr_size = 8
    n_ptrs = 11
    struct_bytes = n_ptrs * ptr_size
    buf = bytearray(NUM_LAYERS * struct_bytes)
    for i in range(NUM_LAYERS):
        for j in range(n_ptrs):
            ptr = layer_weights[i * n_ptrs + j].data_ptr()
            struct.pack_into("Q", buf, (i * n_ptrs + j) * ptr_size, ptr)
    return torch.frombuffer(buf, dtype=torch.uint8).cuda()


class TalkerDecoder:
    """Megakernel-backed Qwen3-TTS talker. Same step()/reset() shape as `model.Decoder`."""

    def __init__(self, model_dir="/workspace/models/qwen3-tts", verbose=True):
        weights = load_weights(model_dir, verbose=verbose)
        self._weights = weights  # keep refs alive
        self._position = 0
        self._embed_weight = weights["embed_weight"]
        self._final_norm_weight = weights["final_norm_weight"]
        self._lm_head_weight = weights["lm_head_weight"]
        self._cos_table = weights["cos_table"]
        self._sin_table = weights["sin_table"]
        self._layer_weights_packed = _pack_layer_weights(weights["layer_weights"])
        self._attn_scale = 1.0 / math.sqrt(HEAD_DIM)

        self._k_cache = torch.zeros(NUM_LAYERS, NUM_KV_HEADS, MAX_SEQ_LEN, HEAD_DIM,
                                    dtype=torch.bfloat16, device="cuda")
        self._v_cache = torch.zeros_like(self._k_cache)

        f32 = dict(dtype=torch.float32, device="cuda")
        bf16 = dict(dtype=torch.bfloat16, device="cuda")
        self._hidden = torch.empty(HIDDEN_SIZE, **bf16)
        self._act = torch.empty(HIDDEN_SIZE, **f32)
        self._res = torch.empty(HIDDEN_SIZE, **f32)
        self._q = torch.empty(Q_SIZE, **f32)
        self._k = torch.empty(KV_SIZE, **f32)
        self._v = torch.empty(KV_SIZE, **f32)
        self._attn_out = torch.empty(Q_SIZE, **f32)
        self._mlp_inter = torch.empty(INTERMEDIATE_SIZE, **f32)
        self._norm_out = torch.empty(HIDDEN_SIZE, **f32)
        self._bmax_vals = torch.empty(4096, **f32)
        self._bmax_idxs = torch.empty(4096, dtype=torch.int32, device="cuda")
        self._out_token = torch.empty(1, dtype=torch.int32, device="cuda")

    def step(self, token_id: int) -> int:
        _decode(
            self._out_token, token_id,
            self._embed_weight, self._layer_weights_packed,
            self._final_norm_weight, self._lm_head_weight,
            self._cos_table, self._sin_table,
            self._k_cache, self._v_cache,
            self._hidden, self._act, self._res,
            self._q, self._k, self._v, self._attn_out,
            self._mlp_inter, self._norm_out,
            self._bmax_vals, self._bmax_idxs,
            NUM_LAYERS, self._position, MAX_SEQ_LEN, self._attn_scale,
        )
        self._position += 1
        return self._out_token.item()

    def step_embeds(self, inputs_embeds):
        """Decode one position from a precomputed input embedding (skip the embed
        lookup). For the Qwen3-TTS talker the per-step input is a SUM of 16
        codebook-group embeddings + a text-stream term (see modeling_qwen3_tts
        forward), so we cannot drive it with a single token id.

        Trick: the kernel reads its layer-0 input as `embed_weight + token_id *
        HIDDEN_SIZE`. Passing `inputs_embeds` as `embed_weight` with `token_id=0`
        makes it consume an arbitrary hidden vector — no kernel change needed.

        `inputs_embeds`: 1-D contiguous bf16 CUDA tensor of length HIDDEN_SIZE.
        Returns the final-norm hidden state (`self._norm_out`, fp32 [HIDDEN_SIZE])
        for the caller to run the LM head / sampling / code predictor in PyTorch.
        """
        emb = inputs_embeds.reshape(-1).to(device="cuda", dtype=torch.bfloat16).contiguous()
        _decode(
            self._out_token, 0,
            emb, self._layer_weights_packed,
            self._final_norm_weight, self._lm_head_weight,
            self._cos_table, self._sin_table,
            self._k_cache, self._v_cache,
            self._hidden, self._act, self._res,
            self._q, self._k, self._v, self._attn_out,
            self._mlp_inter, self._norm_out,
            self._bmax_vals, self._bmax_idxs,
            NUM_LAYERS, self._position, MAX_SEQ_LEN, self._attn_scale,
        )
        self._position += 1
        return self._norm_out

    def reset(self):
        self._position = 0
        self._k_cache.zero_()
        self._v_cache.zero_()
