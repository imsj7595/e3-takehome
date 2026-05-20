"""Python ⇄ C++/CUDA boundary for AlpinDale's megakernel.

This module is the ONLY place that talks to the C++/CUDA side. Everything else in
the project goes through `MegakernelHandle` so we can swap in the HF reference
implementation for dev work on machines without an RTX 5090.

## The binding contract

The C++ side exposes (via pybind11 or ctypes — pick when wiring on the GPU box):

    handle_t megakernel_init(const char* weights_path, MegakernelConfig cfg)
    int      megakernel_step(handle_t h, const int* input_ids, int input_len,
                             int* output_token_out)
    void     megakernel_reset_kv(handle_t h)
    void     megakernel_free(handle_t h)

`step` returns the next token (argmax) given the running KV cache state. The host
loop is responsible for the autoregressive decode — call `step` repeatedly until
EOS or max_len.

See `docs/architecture_notes.md` for the kernel modifications required to support
Qwen3-TTS talker dimensions.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Protocol

import numpy as np

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class MegakernelConfig:
    """Static config passed to the kernel at init time.

    These must match the Qwen3-TTS talker decoder's config exactly. Mismatches
    silently produce garbage — there's no runtime check on the C++ side.
    """

    hidden_size: int
    num_layers: int
    num_attention_heads: int
    num_kv_heads: int
    head_dim: int
    intermediate_size: int
    vocab_size: int        # for the talker, this is the audio-token vocab
    max_seq_len: int
    rope_theta: float = 1_000_000.0  # Qwen3 default; verify against talker config


class KernelBackend(Protocol):
    """Anything that can run a Qwen3-style decode step satisfies this."""

    def step(self, input_ids: np.ndarray) -> int:
        """Run one decode step. Returns the next token id."""
        ...

    def reset(self) -> None:
        """Clear the KV cache (e.g. between utterances)."""
        ...


class MegakernelHandle:
    """Adapter over AlpinDale's CUDA megakernel, driving the Qwen3-TTS talker.

    The actual kernel binding lives in the megakernel repo itself
    (`qwen_megakernel/model_tts.py`, which we author + patch — see
    `megakernel_patches/`). It exposes a torch custom op (`decode`) and a
    `TalkerDecoder` with the exact `step(token_id) -> token_id` / `reset()`
    contract we need, so this class is a thin translation layer rather than a
    fresh pybind/ctypes binding.

    The megakernel package is imported from `MEGAKERNEL_PATH` (default
    `/workspace/qwen_megakernel`). Importing `model_tts` triggers the JIT build,
    so first construction takes a few seconds; the kernel then runs at
    ~1,196 tok/s for the talker (see docs/architecture_notes.md §9).

    NOTE: the kernel does argmax decode token-by-token. Prefill here is fed one
    token at a time through `step()` (the talker's two-stream embedding-sum
    prefill is an HF-side concern; the decode loop is the latency-critical path
    the kernel owns). The kernel is verified numerically faithful to the HF
    reference (§11) — the transformer hidden states match to bf16 noise.
    """

    def __init__(self, weights_path: str, config: MegakernelConfig) -> None:
        self.config = config
        self.weights_path = weights_path
        self._dec = None
        self._load()

    def _load(self) -> None:
        import os
        import sys

        mk_path = os.environ.get("MEGAKERNEL_PATH", "/workspace/qwen_megakernel")
        if mk_path not in sys.path:
            sys.path.insert(0, mk_path)

        # These must be set before importing model_tts (it triggers the JIT build,
        # baking the compile-time constants). vocab=3072 keeps the LM head in
        # bounds; LDG_LM_NUM_BLOCKS=16 sizes LM-head parallelism for the small
        # talker vocab. The LM-head reduction fix (§11) is in kernel.cu itself.
        os.environ.setdefault("LDG_VOCAB_SIZE", str(self.config.vocab_size))
        os.environ.setdefault("LDG_LM_NUM_BLOCKS", "16")

        try:
            from qwen_megakernel.model_tts import TalkerDecoder as _MKTalker
        except ImportError as e:
            raise RuntimeError(
                f"Could not import the megakernel from {mk_path!r}. Clone AlpinDale's "
                "repo there and apply megakernel_patches/, or set MEGAKERNEL_PATH. "
                "See README → Setup."
            ) from e

        logger.info("Loading megakernel talker from %s (JIT build on first run)", self.weights_path)
        self._dec = _MKTalker(self.weights_path, verbose=False)

    def step(self, input_ids: np.ndarray) -> int:
        """Run a single decode step. Returns the next token id (argmax).

        `input_ids` follows the `KernelBackend` contract (a 1-D array); the
        megakernel consumes one token per step, so we feed the last id.
        """
        if self._dec is None:
            raise RuntimeError("MegakernelHandle not loaded")
        tok = int(np.asarray(input_ids).reshape(-1)[-1])
        return int(self._dec.step(tok))

    def reset(self) -> None:
        if self._dec is not None:
            self._dec.reset()


class HuggingFaceBackend:
    """Reference backend that runs the talker via Hugging Face Transformers.

    Slow but correct. Used by:
      - `verify_correctness.py` as the ground truth.
      - dev work on machines without an RTX 5090.

    The talker is an autoregressive Qwen3-style LM whose vocabulary is audio
    tokens. We drive it one token at a time with a KV cache so the `step()`
    contract matches `MegakernelHandle`.

    Implementation note: `transformers` 5.x removed (and 4.57.3 never exposed at
    top level) the `qwen3_tts` model type, so `AutoModelForCausalLM(...).talker`
    is not importable from a stock install. But the talker backbone *is* a
    standard Qwen3 decoder (same dims as Qwen3-0.6B except vocab; see
    architecture_notes §2), so we build a `transformers.Qwen3Model` with the
    talker config and load the talker tensors straight from the safetensors
    (`talker.model.layers.*`, `talker.model.codec_embedding`, `talker.codec_head`,
    `talker.model.norm`). This is the faithful HF Qwen3 forward on the real
    weights — the ground truth used in §11's verification.
    """

    def __init__(self, model_path: str, config: MegakernelConfig) -> None:
        self.config = config
        self.model_path = model_path
        self._model = None
        self._embed = None  # codec_embedding (vocab, hidden)
        self._head = None   # codec_head (vocab, hidden), untied
        self._tokens: list[int] = []
        self._device = "cpu"
        self._dtype = None
        logger.warning(
            "HuggingFaceBackend is the reference impl (eager). Expect ~36 tok/s, not 1000+."
        )
        self._load()

    def _load(self) -> None:
        import glob
        import os

        try:
            import torch
            from safetensors.torch import load_file
            from transformers import Qwen3Config
            from transformers.models.qwen3.modeling_qwen3 import Qwen3Model
        except ImportError as e:
            raise RuntimeError(
                "HuggingFaceBackend requires `torch`, `transformers`, `safetensors`. "
                "Install via `pip install -r requirements.txt`."
            ) from e

        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        self._dtype = torch.bfloat16 if self._device == "cuda" else torch.float32
        c = self.config

        state: dict = {}
        for f in sorted(glob.glob(os.path.join(self.model_path, "*.safetensors"))):
            state.update(load_file(f))
        if not state:
            raise RuntimeError(f"No *.safetensors found in {self.model_path!r}")

        cfg = Qwen3Config(
            hidden_size=c.hidden_size, num_hidden_layers=c.num_layers,
            num_attention_heads=c.num_attention_heads, num_key_value_heads=c.num_kv_heads,
            head_dim=c.head_dim, intermediate_size=c.intermediate_size,
            rms_norm_eps=1e-6, rope_theta=c.rope_theta, vocab_size=c.vocab_size,
            max_position_embeddings=c.max_seq_len, attention_bias=False,
            hidden_act="silu", tie_word_embeddings=False, attention_dropout=0.0,
        )
        logger.info("Building HF Qwen3 reference talker from %s on %s", self.model_path, self._device)
        model = Qwen3Model(cfg).to(self._device).to(self._dtype).eval()

        sd = {}
        suffixes = [
            "input_layernorm.weight", "self_attn.q_proj.weight", "self_attn.k_proj.weight",
            "self_attn.v_proj.weight", "self_attn.q_norm.weight", "self_attn.k_norm.weight",
            "self_attn.o_proj.weight", "post_attention_layernorm.weight",
            "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight",
        ]
        for i in range(c.num_layers):
            for suf in suffixes:
                sd[f"layers.{i}.{suf}"] = state[f"talker.model.layers.{i}.{suf}"]
        sd["norm.weight"] = state["talker.model.norm.weight"]
        model.load_state_dict(sd, strict=False)  # embed_tokens unused (we pass inputs_embeds)

        self._model = model
        self._embed = state["talker.model.codec_embedding.weight"].to(self._device).to(self._dtype)
        self._head = state["talker.codec_head.weight"].to(self._device).to(self._dtype)

    def step(self, input_ids: np.ndarray) -> int:
        import torch

        if self._model is None:
            raise RuntimeError("HuggingFaceBackend not loaded")

        # Maintain the running prefix and recompute (simple + exact). The decode
        # loop is short (a few hundred audio tokens); this is the reference path.
        self._tokens.append(int(np.asarray(input_ids).reshape(-1)[-1]))
        ids = torch.tensor([self._tokens], device=self._device)
        with torch.inference_mode():
            emb = torch.nn.functional.embedding(ids, self._embed)
            h = self._model(inputs_embeds=emb, use_cache=False).last_hidden_state[:, -1, :]
            logits = h.float() @ self._head.float().T
        return int(torch.argmax(logits[0]).item())

    def reset(self) -> None:
        self._tokens.clear()


def get_backend(name: str, weights_path: str, config: MegakernelConfig) -> KernelBackend:
    """Factory. `name` is one of 'megakernel' or 'hf'.

    Selected via the BACKEND env var or --backend CLI flag in the scripts.
    """
    name = (name or os.environ.get("BACKEND", "megakernel")).lower()
    if name == "megakernel":
        return MegakernelHandle(weights_path, config)
    if name in ("hf", "huggingface", "reference"):
        return HuggingFaceBackend(weights_path, config)
    raise ValueError(f"Unknown backend: {name!r}. Expected 'megakernel' or 'hf'.")
