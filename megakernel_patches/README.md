# Megakernel patches for Qwen3-TTS talker

This directory contains the changes needed to adapt AlpinDale's `qwen_megakernel`
(originally tuned for Qwen3-0.6B) to the Qwen3-TTS talker decoder. **Single-step
argmax verified bit-for-bit against the HF reference.** Multi-step has a known
KV cache divergence (see `docs/architecture_notes.md` §11).

## Files

- `model_tts.py` — drop-in sibling of `qwen_megakernel/qwen_megakernel/model.py`.
  Loads the talker's untied codec embedding + codec head and re-uses
  the existing decode kernel.
- `kernel.cu.patch` — one 3-line change to `csrc/kernel.cu` making
  `LDG_VOCAB_SIZE` overridable from the build flags.
- `build.py.patch` — one-line addition to `qwen_megakernel/build.py` exposing
  `LDG_VOCAB_SIZE` as an env-controlled `-D` flag.

## How to apply (on an RTX 5090 box)

```bash
# 1. Clone AlpinDale's repo next to ours
git clone https://github.com/AlpinDale/qwen_megakernel.git /workspace/qwen_megakernel
cd /workspace/qwen_megakernel

# 2. Apply the two patches
cd csrc
patch < /path/to/this/repo/megakernel_patches/kernel.cu.patch
cd ..
cd qwen_megakernel
patch < /path/to/this/repo/megakernel_patches/build.py.patch
cd ..

# 3. Drop in the Qwen3-TTS loader
cp /path/to/this/repo/megakernel_patches/model_tts.py qwen_megakernel/

# 4. Set env vars for talker shapes, then exercise the kernel
export LDG_VOCAB_SIZE=3072
export LDG_LM_NUM_BLOCKS=16
export QWEN3_TTS_PATH=/workspace/models/qwen3-tts

python -c "from qwen_megakernel.model_tts import TalkerDecoder; \
           d = TalkerDecoder('/workspace/models/qwen3-tts'); \
           print('first step:', d.step(2149))"
# Should print: first step: 746
```

## Why the patches are tiny

The Qwen3-TTS talker uses the same transformer backbone as Qwen3-0.6B
(see `docs/architecture_notes.md` §2). The only architectural differences
that touch the megakernel are:

| Change | Qwen3-0.6B | Qwen3-TTS talker | Where it's handled |
|--------|------------|------------------|--------------------|
| vocab size | 151,936 | 3,072 | `kernel.cu.patch` + `build.py.patch` |
| embed ↔ head tying | tied | untied (separate tensors) | `model_tts.py` weight loader |
| RoPE scaling | none | M-RoPE (config-only) | No kernel change — see notes §3.3 |

Everything else (hidden_size=1024, 28 layers, 16/8 GQA heads, head_dim=128,
intermediate=3072, RoPE base 1e6, RMSNorm eps 1e-6) is identical and required
no kernel modification.
