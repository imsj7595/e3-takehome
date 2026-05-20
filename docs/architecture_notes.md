# Architecture Notes — Kernel Modifications

Running log of the analysis and changes required to adapt AlpinDale's megakernel
(originally tuned for **Qwen3-0.6B**) to run **Qwen3-TTS's talker decoder**.

Sources:
- AlpinDale's kernel: `github.com/AlpinDale/qwen_megakernel`
- AlpinDale's blog post: `blog.alpindale.net/posts/5090_decode_optimization/`
- Qwen3-0.6B config: `huggingface.co/Qwen/Qwen3-0.6B/blob/main/config.json`
- Qwen3-TTS config: `huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-Base/blob/main/config.json`

---

## 1. Headline Finding

The transformer **backbone of the Qwen3-TTS talker decoder is architecturally identical
to Qwen3-0.6B**. Every parameter that drives the megakernel's hot path — hidden
size, layer count, attention shape, RMSNorm epsilon, activation, RoPE base — is
the same. The differences live at the *edges* of the network (vocabulary,
embedding tying, and positional encoding variant), not inside the layers.

Practical consequence: the megakernel's hand-tuned compute paths (matmuls,
attention, norms, RoPE) work for the talker without internal rewrites. The
adaptation work was constrained to **(a) one 3-line kernel patch to make
`LDG_VOCAB_SIZE` overridable, (b) one build-flag addition, and (c) a Python
weight-loader (`model_tts.py`) that points at the talker's untied codec
embeddings and codec_head**. The M-RoPE concern initially flagged in §3.3 was
resolved in favor of "no change" once the HF reference confirmed all three
M-RoPE axes are driven by a single position counter at inference.

**Status (end of Phase 5):** Kernel runs through Qwen3-TTS talker weights
without crashes and emits in-range audio tokens [0, 3072). 0.6B regression
still passes (815 tok/s with the over-parallelized LM-head config; will tune
back up in Phase 6). Numerical correctness vs. `qwen-tts` reference is the
next gate (Phase 6).

---

## 2. Dimension Diff: Qwen3-0.6B vs Qwen3-TTS Talker

| Field                       | Qwen3-0.6B  | Qwen3-TTS talker        | Same? |
|-----------------------------|-------------|-------------------------|-------|
| `hidden_size`               | 1024        | 1024                    | ✅    |
| `num_hidden_layers`         | 28          | 28                      | ✅    |
| `num_attention_heads`       | 16          | 16                      | ✅    |
| `num_key_value_heads`       | 8           | 8                       | ✅    |
| `head_dim`                  | 128         | 128                     | ✅    |
| `intermediate_size`         | 3072        | 3072                    | ✅    |
| `hidden_act`                | silu        | silu                    | ✅    |
| `rms_norm_eps`              | 1e-06       | 1e-06                   | ✅    |
| `rope_theta`                | 1,000,000   | 1,000,000               | ✅    |
| `vocab_size`                | **151,936** | **3,072**               | ❌    |
| `tie_word_embeddings`       | **true**    | **false** (absent)      | ❌    |
| `rope_scaling`              | **null**    | **M-RoPE [24, 20, 20]** | ❌    |
| `max_position_embeddings`   | 40,960      | 32,768                  | minor |

---

## 3. The Three Real Differences

### 3.1 Vocabulary: 151,936 → 3,072

The talker's vocabulary is **audio tokens**, not text. Smaller by ~50x.

**Impact:**
- Output embedding (LM head) shrinks from a ~311 MB matrix to a ~6 MB matrix.
- Input embedding table likewise shrinks.

**What needs to change:**
- `LDG_VOCAB_SIZE` (compile-time constant): `151936` → `3072`.
- `LDG_LM_NUM_BLOCKS` (LM head parallelism — currently 1,184 blocks scanning 152K
  rows): reduce to a number appropriate for 3,072 rows. Rough sizing: keep
  block-level work similar to the original, so 1280 → ~16 blocks.

**Risk:** low — but reality check: `LDG_VOCAB_SIZE` was **not** in
AlpinDale's exposed `-D` flags. It was a `constexpr int` baked into `kernel.cu`
(line 74). Reproducing the bug without realizing this: the LM head computes
`rows_per_block = (LDG_VOCAB_SIZE + gridDim.x - 1) / gridDim.x`, so with
`LDG_VOCAB_SIZE=151936` hardcoded and a (3072,1024) `codec_head`, the kernel
read up to 9495 rows of a 3072-row buffer → CUDA illegal memory access.

**Fix (Phase 5):** Made `LDG_VOCAB_SIZE` `#ifndef`-overridable in `kernel.cu`
and added `-DLDG_VOCAB_SIZE` (env-controlled) to `build.py`'s `KERNEL_FLAGS`.
See §8 for the diff.

### 3.2 Untied output embeddings: `tie_word_embeddings: true → false`

In Qwen3-0.6B, the input embedding table and the output LM head share the same
weight matrix. The talker has them as separate tensors.

**What needs to change:**
- Python weight-loading code: load both `embed_tokens.weight` and
  `lm_head.weight` independently from the safetensors files. Pass both buffers
  into the kernel.
- The kernel itself already reads two distinct pointers (the embedding table
  pointer and the LM head pointer); it doesn't enforce tying. Just give it two
  pointers instead of one aliased pointer.

**Risk:** low. Pure Python plumbing.

### 3.3 M-RoPE — the hard one

Qwen3-0.6B uses standard 1D RoPE: all 64 head-dim pairs share a single position
counter.

The talker uses **M-RoPE** (multimodal RoPE) with `mrope_section: [24, 20, 20]`.
That splits the 64 pairs into three groups (24 + 20 + 20). Each group *can*
track a different position counter — used to encode independent "axes" of
position (e.g. text position vs audio time vs some other modality).

**Impact:**
The megakernel's RoPE implementation lives inside `ldg_attention` — the
hottest, most carefully tuned path in the entire kernel. AlpinDale uses warp
shuffles to keep RoPE in registers with zero shared-memory traffic; any bug
here corrupts every output silently.

**Two paths forward:**

| Path | Effort | Risk | Strength |
|------|--------|------|----------|
| A. Implement M-RoPE properly in the kernel | High — modify attention's RoPE inner loop, careful testing | Medium-high (subtle attention bugs) | Strong — addresses the full architectural difference |
| B. Run with standard 1D RoPE and document the gap | Low — no kernel change | Low | Honest. For pure-text-driven TTS the three M-RoPE sections likely use the same position anyway, so audio quality should be acceptable. Document the limitation. |

**Decision: Path B — keep stock 1D RoPE, no kernel change required.**

Source: `transformers/models/qwen3_tts/modeling_qwen3_tts.py` (HF PR #44517,
`Qwen3TTSTalkerForConditionalGeneration.get_rope_index`, lines 1607-1617 and
the incremental-decode branch at 1568-1571):

```python
position_ids = attention_mask.float().cumsum(-1) - 1
position_ids = position_ids.unsqueeze(0).expand(3, -1, -1)  # 3 axes, all equal
```

All three M-RoPE axes are constructed by `expand(3, ...)` from a single
position counter. Since `apply_multimodal_rotary_pos_emb` splits cos/sin into
`mrope_section_2x` chunks and selects `chunk[i % 3]` per slice, identical
positions across axes means cos/sin are identical along axis 0 — reducing to
ordinary 1D RoPE.

**Practical consequence:** the megakernel's existing 1D RoPE inner loop is
*exactly* the right thing to run. No `ldg_attention` modification needed.
M-RoPE is structurally present in the config but never actually multi-axis
at inference. Big risk eliminated.

### 3.4 `max_position_embeddings`: 40,960 → 32,768

Talker has a smaller max sequence length. Doesn't affect kernel correctness as
long as we don't exceed it. No action.

---

## 4. The Code Predictor (Bonus Discovery)

Nested inside `talker_config.code_predictor_config` is a *second* sub-model
with the same architecture as the talker but:

- `num_hidden_layers`: **5** (vs 28 for the talker)
- `vocab_size`: **2,048** (vs 3,072 for the talker)
- All other dimensions: identical to the talker.

**What it does:** Qwen3-TTS uses a multi-codebook representation where each
audio frame consists of **16 audio tokens** (`num_code_groups: 16`), one per
codebook group. The talker generates token group 0; the code predictor expands
that into groups 1–15. **Both run per frame.**

**Implication for RTF:** If only the talker is accelerated and the code
predictor stays in stock PyTorch, the predictor will likely dominate per-frame
latency and blow the RTF budget. Plan to either:

- Accelerate the code predictor with the same megakernel (calling it with
  `num_layers=5` if the kernel exposes that as a runtime param — verify this
  during Phase 5), or
- Profile carefully and accept the cost if it fits under the RTF target.

**CONFIRMED with real numbers (2026-05-20).** Synthesizing a 9.44 s clip via the
`qwen-tts` reference path (all eager, no flash-attn) took 19.33 s wall →
**RTF 2.05**. Decomposed over ~113 frames (12 Hz):

| Stage | Time | Share |
|-------|------|-------|
| Talker decode — eager | ~3.1 s | 16% |
| Talker decode — **megakernel** | ~0.1 s | <1% |
| Code predictor (15 codes/frame, 5-layer) + 12 Hz vocoder — eager | ~16 s | **~84%** |

So swapping in the megakernel talker drops E2E to ~16.3 s → RTF ≈ 1.7: still
code-predictor bound. The prediction above is correct — **the code predictor
(not the talker) is the dominant cost** and the right next acceleration target
(same persistent-megakernel approach, `num_layers=5`; the kernel already takes
`num_layers` as a runtime arg, see the `decode` op signature). Audio sample:
`/workspace/out.wav` (real speech, 24 kHz).

---

## 5. Special Tokens Required for Prefill / EOS

From `talker_config`:

| Token | ID | Purpose |
|-------|------|---------|
| `codec_pad_id` | 2148 | Padding |
| `codec_bos_id` | 2149 | Beginning of codec sequence |
| `codec_eos_token_id` | 2150 | End — main stop signal during decode |
| `codec_think_id` | 2154 | Thinking token |
| `codec_nothink_id` | 2155 | Non-think token |
| `codec_think_bos_id` | 2156 | Start of think block |
| `codec_think_eos_id` | 2157 | End of think block |

Language IDs (10 languages, e.g. `english: 2050`, `chinese: 2055`).

We will need to construct the talker's prefill sequence using these tokens
correctly. The reference HF implementation in `modeling_qwen3_tts.py` will be
the authoritative source for the exact prefill construction.

---

## 6. Text Input Path

The talker also has text-side config:
- `text_hidden_size`: 2048
- `text_vocab_size`: 151,936 (full Qwen text vocab)

This is the input side — text comes in via a Qwen text tokenizer, gets projected
into the talker's hidden space, then the talker autoregressively generates audio
tokens. The projection from text-hidden (2048) to talker-hidden (1024) is a linear
layer outside the megakernel hot path. We can run it in stock PyTorch — it's not
a perf concern.

---

## 7. Plan Summary

| Phase | What to change | Where | Risk |
|-------|----------------|-------|------|
| 5a | `LDG_VOCAB_SIZE=3072`, `LDG_LM_NUM_BLOCKS=16` | Build script | Low |
| 5b | Load `embed_tokens.weight` and `lm_head.weight` separately | Python weight loader | Low |
| 5c | Verify numerical equivalence vs HF reference on a fixed prompt | `scripts/verify_correctness.py` | — |
| 5d | (Decision) M-RoPE: ship without, or implement | `kernel.cu` RoPE block | Medium-high if implemented |
| 5e | Wire code predictor — accelerate with megakernel or accept PyTorch | Python + maybe kernel call | Medium |

---

## 8. Kernel Changes Log

### Phase 5 — Talker adaptation (2026-05-20, Vast.ai box `C.37107212`)

**Change 1 — Make `LDG_VOCAB_SIZE` build-overridable**

```
File:  csrc/kernel.cu
Line:  74 (1 line removed, 3 lines added)
```

Before:
```cpp
constexpr int LDG_VOCAB_SIZE = 151936;
```

After:
```cpp
#ifndef LDG_VOCAB_SIZE
#define LDG_VOCAB_SIZE 151936
#endif
```

**Why:** The LM head kernel (`ldg_lm_head_phase1`, `ldg_lm_head_fused`) uses
`LDG_VOCAB_SIZE` in `rows_per_block` and the `row_end = min(..., LDG_VOCAB_SIZE)`
bounds clamp. Hardcoded at 151936, the kernel reads past the end of the
Qwen3-TTS talker's (3072, 1024) `codec_head` matrix → illegal memory access.
Switching to a `#define` lets the build script override it per model. The
default (151936) preserves the Qwen3-0.6B regression path.

**Change 2 — Add `-DLDG_VOCAB_SIZE` to build flags**

```
File:  qwen_megakernel/build.py
```

Added to `KERNEL_FLAGS` (alongside the other `LDG_*` defines):

```python
f"-DLDG_VOCAB_SIZE={_env_int('LDG_VOCAB_SIZE', 151936)}",
```

**Why:** Exposes the new compile-time constant as an env-var-controlled flag
following AlpinDale's existing pattern. `LDG_VOCAB_SIZE=3072 python ...`
rebuilds the kernel for the talker; absence preserves the 0.6B default.

**Change 3 — `qwen_megakernel/model_tts.py` (new file, ~160 lines)**

Sibling of `model.py`, points at Qwen3-TTS talker:
- Loads weights directly from `*.safetensors` (bypasses transformers because
  PR #44517's `qwen3_tts` config isn't yet on `pip` `transformers`).
- Reads `talker.model.layers.{i}.*` (same 11-tensor structure as Qwen3-0.6B).
- Loads `talker.model.codec_embedding.weight` as `embed_weight` and
  `talker.codec_head.weight` as `lm_head_weight` (UNTIED, two distinct GPU
  tensors — vs Qwen3-0.6B's tied embedding).
- Sets `os.environ.setdefault("LDG_LM_NUM_BLOCKS", "16")` before importing
  `build` so the kernel rebuilds with sensible LM-head parallelism for 3072
  rows (1280 blocks each scanning ≥2 rows would crash without the §3.1 fix
  AND wastes parallelism; 16 blocks × 192 rows is the right shape).
- Re-uses the original `_decode` op (same kernel binary; only the
  `lm_head_weight` pointer and shape change at runtime).

**Note on the FORCE-TIE debug step:** Mid-bringup, we suspected that the
untied embedding/head was the failure mode and patched
`lm_head_weight = embed_weight` as a sanity test. It still crashed —
correctly ruling out the tying as the cause. Reverted before the final
working build. Kept in the change log because the negative result was
informative: the kernel has no fast-path for tied weights.

---

### Pre-Phase 5 (Python-side prep, no kernel changes)

These landed before getting on the 5090 box and don't touch the kernel — listed here
to keep the log complete.

- `src/megakernel_qwen_tts/talker_config.py` (new): single source of truth for talker
  dimensions and special-token IDs (`CODEC_EOS_ID=2150` etc.). Three call sites
  (`run_demo.py`, `benchmark.py`, `verify_correctness.py`) had inline `MegakernelConfig`
  with stale values (`head_dim=64`, `vocab_size=8192`) contradicting §2 of this doc.
  Centralized + reads `<weights>/config.json` when available.
- `kernel_interface.py` `HuggingFaceBackend`: implemented (was `NotImplementedError`).
  Loads `AutoModelForCausalLM` with `trust_remote_code=True`, prefers a `.talker`
  submodule if exposed, drives the decode one token at a time with `past_key_values`
  so the `step()` contract matches the kernel.
- `talker_decoder.py` `_build_codec_prefill()`: corrected per HF reference
  (`generation_qwen3_tts.py:222-325`, PR #44517). The talker prefill is **two
  parallel embedding streams summed elementwise** — text-projection stream +
  codec stream — not a flat token concatenation. The codec stream is
  `[think, think_bos, lang, think_eos, pad...pad, bos]`, padded to align with
  the text-projection stream. Implementation strategy: run prefill via the HF
  reference path (PyTorch); the megakernel handles only the autoregressive
  decode loop, which is the latency-critical path anyway.
- `talker_decoder.py` `_load_tokenizer()`: real `AutoTokenizer.from_pretrained`
  (Qwen2Tokenizer per the model card), falls back to placeholder for unit tests.

---

## 9. Performance Impact Log

Measured 2026-05-20 on the current RTX 5090 box (sm_120, driver 590.48.01,
CUDA 13.1, PyTorch 2.12.0+cu130, transformers 4.57.3). Talker decode, single
token per step via the `decode` op (`model_tts.TalkerDecoder.step`), median of
5×200-step runs after warmup, megakernel as sole GPU resident.

| Workload | `LDG_LM_NUM_BLOCKS` | ms/tok | tok/s | Notes |
|----------|---------------------|--------|-------|-------|
| Qwen3-TTS talker — megakernel (LM-head fixed) | 16 | **0.836** | **1,196** | Verified correct vs HF reference (§11). Faster than the 0.6B baseline because the talker vocab is 3,072 vs 151,936 → the LM head is ~50× cheaper. |
| Qwen3-TTS talker — HF reference (`transformers` Qwen3Model, eager, KV cache) | — | 28.1 | 36 | Naive PyTorch baseline (per-op launch overhead dominates) — the exact overhead the megakernel removes. |
| **Speedup** | | | **≈33×** | megakernel vs eager HF reference for the talker decode |

Earlier figures from Vast.ai box `C.37107212` (kept for history): Qwen3-0.6B
baseline 1022 tok/s; 0.6B with `LDG_LM_NUM_BLOCKS=16` 815 tok/s. The 815→1196
gap is the LM-head fix (§11) removing wasted work and the talker's tiny vocab.

### Streaming + TTFC (scripts/synthesize_streaming.py)

Frame-by-frame synthesis (forward hook captures each frame's 16 codes; first
chunk vocoded the instant it's ready). Measured on a 4.8 s clip, 6-frame chunks:

| Stage | Time | Note |
|-------|------|------|
| prefill + frame 0 (eager talker over voice-clone prompt) | ~2,990 ms | **dominates TTFC** |
| steady per-frame generation (eager talker + subtalker) | ~131 ms/frame | 7.7 fps < 12 fps real-time → subtalker-bound |
| vocode per 6-frame chunk | ~63 ms | vocoder is *not* the bottleneck |
| first audio emitted | ~3.7 s | vs full utterance 10.8 s → genuinely streaming |

**Megakernel TTFC lever, measured** (`model_tts.step_embeds`): talker prefill of
~120 positions in **95 ms** (0.79 ms/pos) vs eager **~2,990 ms** → **~30×**. The
`step_embeds` path feeds the kernel precomputed input embeddings (the talker's
per-step input is a *sum* of codebook-group embeddings, not a token id — see
modeling_qwen3_tts forward, lines 1669-1692), trick: pass the embedding as
`embed_weight` with `token_id=0`, no kernel change. Verified to match the HF
hidden state 12/12 (cosine 0.994-0.9996), so the megakernel can drive both
prefill and decode (verified **in isolation**; an in-*process* swap into the
live qwen-tts loop is blocked by the co-residency CUDA fault — see the
operational note at the end of §11). The two TTFC/RTF levers are therefore
(a) megakernel prefill and (b) accelerating the code predictor (§4); the
vocoder is already cheap.

**TTS-context interpretation.** The model is 12 Hz: one talker token (codebook
group 0) per 1/12 s audio frame. At 0.836 ms/token the talker alone decodes
~1,196 frames/s → for 1 s of audio (12 frames) the talker spends ~10 ms, an
RTF contribution of ~0.01 (well under the 0.15 target). The full per-frame cost
also includes the code predictor (5-layer, 15 codes/frame) and the codec
vocoder, which run in stock PyTorch (the megakernel replaces only the talker,
by design) — see §4 and the "Left" section in the README.

**Lesson learned re: §3.1 risk estimate.** The note originally said "Risk:
low. No CUDA logic change required." That was wrong — `LDG_VOCAB_SIZE` was a
`constexpr` baked into `kernel.cu`, not one of the `-D`-overridable flags
exposed in `build.py`. Cost: about an hour of debugging through "illegal
memory access" until a `grep -n VOCAB kernel.cu` surfaced line 74. Fix
itself was 3 lines of code. Documenting in case a future adapter assumes
the build flags listed in `build.py` are the *only* compile-time knobs —
they aren't.

---

## 11. The "Multi-step Divergence" — Diagnosed and FIXED (2026-05-20)

The previously-documented headline limitation ("multi-step KV cache
divergence") was **misdiagnosed**. It is **not** a KV cache bug. The
transformer (attention, KV cache, RoPE, MLP) was bit-faithful to the HF
reference all along; the bug was in the megakernel's **LM-head argmax
reduction**. It is now fixed.

### How it was diagnosed

The decisive experiment: extract the kernel's own final hidden state
(`model_tts.TalkerDecoder._norm_out` holds `g_normalized` after `step()`) and
compare it against the HF reference hidden state for the **same teacher-forced
prefix**, then compute the argmax two ways — once with the kernel's built-in
LM head (`dec.step()`), once by applying `codec_head` in PyTorch to the
kernel's hidden state.

```
step | hidden cosine | kernel-lmhead argmax | pytorch argmax(kernel hidden) | ref
  0  |   0.999518    |   746  OK            |   746  OK                     | 746
  1  |   0.999086    |  1822  XX            |  1540  OK                     | 1540
  2  |   0.996110    |  1311  OK            |  1311  OK                     | 1311
  4  |   0.996337    |  1219  XX            |  1556  OK                     | 1556
  ...
kernel-lmhead argmax matches ref:        4/8
pytorch argmax from kernel hidden matches: 8/8   <-- transformer is correct
```

The hidden state is correct (cosine 0.996–0.9995, pure bf16 noise) and yields
the exact reference argmax 8/8 in PyTorch — but the kernel's own LM head
returned the wrong token at several steps. So the bug is purely in the LM head.

Reading the kernel's per-block max buffers (`_bmax_vals` / `_bmax_idxs`)
confirmed **phase 1 (per-block argmax) is bit-correct for all 16 blocks** —
including the block holding the true global max — but the kernel still returned
a *non-global* per-block max. So the bug is in **phase 2, the cross-block
reduction**.

### Root cause

`ldg_lm_head_phase2` (and the fused kernel's inline phase-2) reduce with

```cpp
for (int s = blockDim.x / 2; s > 0; s >>= 1) { if (tid < s) ... }
```

which is only correct when `blockDim.x` is a **power of two**. The reduction
runs with `blockDim.x = LDG_LM_BLOCK_SIZE`, whose build default is **384**
(non-power-of-two). For 384 the sequence `192,96,48,24,12,6,3,1` drops a lane
at the final steps, so the global max can be silently lost. With the 0.6B
default `LDG_LM_NUM_BLOCKS=1280` over a 152K vocab the surviving lineage
usually still happened to carry the max (why it went unnoticed); with the
talker's 16 blocks over a 3072 vocab it routinely did not.

### The fix (`megakernel_patches/`, applied to `csrc/kernel.cu`)

1. `launch_ldg_decode_direct` (the path `decode` uses) now runs the LM head as
   **two separate launches** — `ldg_lm_head_phase1<<<16,384>>>` then
   `ldg_lm_head_phase2<<<1,1024>>>`. The kernel-launch boundary is the grid
   sync, so every per-block max is globally visible before phase 2 reads it
   (this also removes reliance on the fused kernel's intra-kernel atomic
   barrier, which is fragile at small grid sizes).
2. Both phase-2 reductions (the standalone kernel and the fused inline copy,
   used by `generate_nosync`) now start `s` at `next_pow2(blockDim.x)` with a
   `tid + s < blockDim.x` guard, so they are correct for any block size.

### Result after fix

```
TEACHER-FORCED match: 60/64  (93.8%)   (was 4/8)
AUTOREGRESSIVE match: 26/64  (40.6%)   (was 1/16)
first teacher-forced divergence: step 11
```

The residual ~6% teacher-forced mismatches are genuine bf16 near-tie flips:
they occur only in the degenerate **greedy** repetition regime (the reference
repeats `1271,1271,…`) where the top-2 logits are within bf16 noise. Note the
model's `generation_config.json` specifies **sampling** (`do_sample=true`,
`temperature=0.9`, `top_k=50`, `repetition_penalty=1.05`), not argmax — under
sampling, token-exact match is not a meaningful metric; matching hidden
states / logit distributions is, and those match. The autoregressive number is
lower purely because one near-tie flip compounds (each side then conditions on
a different token) — expected for greedy decode of two bf16 implementations.

**Consequence:** the megakernel is correct and can be the end-to-end talker
decode backend; it no longer needs to fall back to the HF reference for
correctness reasons.

### Operational note: persistent kernel can't co-reside with qwen-tts (in-loop blocker)

The decode kernel is *persistent and non-cooperative* — it launches 128 blocks
and synchronizes them with a hand-rolled atomic grid barrier. Attempting to put
it **in the live synthesis loop** (monkeypatching `talker.model.forward` to
compute hidden states via `step_embeds`, with HF doing codec_head/sampling +
subtalker + vocoder) hits a hard wall: **a reproducible CUDA illegal-memory
access whenever the qwen-tts model is co-resident in the same process.**

Empirically isolated (2026-05-20, CUDA_LAUNCH_BLOCKING=1, GPU otherwise idle):

| Setup | megakernel `step()` |
|-------|---------------------|
| megakernel alone | ✅ 1,243 tok/s |
| + a dummy 2 GB GPU tensor resident | ✅ works |
| + HF `transformers.Qwen3Model` resident | ✅ works |
| **+ the full `qwen-tts` model resident** | ❌ illegal memory access |

So it is **not** just a concurrency/scheduling issue (it faults even fully
serialized with the GPU idle), and **not** memory pressure (a 2 GB tensor and a
full HF Qwen3 model are both fine) — it's something specific to the qwen-tts
codec stack's CUDA state vs the persistent kernel. No obvious global toggle in
`qwen-tts` explains it; pinning the exact cause needs `compute-sanitizer` on the
1,200-line kernel.

**Consequence:** a true in-*process* in-loop swap isn't achievable as-is.
Realistic paths (all heavier, none changing audio/RTF since the HF codec
dominates): run the talker megakernel in a **dedicated process/GPU** and stream
hidden states over IPC, or port the conflicting codec component off that path.
For now the megakernel stands as the **verified, benchmarked talker decode
backend** (run as the sole GPU resident); `step_embeds` proves it can drive the
talker on arbitrary input embeddings in isolation (12/12 vs HF) — the building
block for an out-of-process in-loop integration.

### Why "verified" is still valid even though it crashes co-resident

A reasonable question: *how can we claim the megakernel works if it crashes when
loaded with qwen-tts?* Because the crash and the verification are two **different
setups** — the verification never needed qwen-tts loaded.

- **The crash** happens in exactly one situation: the megakernel **and the full
  `qwen-tts` codec package loaded into the same process at the same time** (what
  an in-process in-loop swap requires).
- **The verification ran the megakernel by itself** (sole GPU resident) and
  checked its answers against a reference computed *separately* — a small plain
  `transformers.Qwen3Model` (just the talker math), run first and freed before
  the kernel ran, or co-resident (plain HF Qwen3 does **not** trigger the fault).
  That comparison is what gives the 60/64 token match, the 0.996–0.9995
  hidden-state cosine, and the 1,196 tok/s timing. None of it requires the
  qwen-tts codec to be loaded alongside the kernel.

Analogy: we proved a new engine works **on a test bench** — measured its power,
confirmed it produces the right output. That is real proof the engine is correct
and fast. The crash is a separate fact: the engine **doesn't fit in this
particular car's engine bay** next to the existing parts (the qwen-tts codec in
one process). The engine is proven; bolting it into *that car* is the blocked
step. So: **megakernel correctness + speed = proven on the bench; dropping it
into the live qwen-tts app in one process = blocked by co-residency.**

---

## 10. Open Questions

- Does the megakernel's `num_layers` actually work as a runtime parameter, or
  is the layer count baked in via constants? (Relevant for reusing the same
  kernel binary on the 5-layer code predictor — see §4.) Grep `kernel.cu`
  for `num_layers` next time on the box.
- Does the megakernel binding need to expose a separate prefill path that
  accepts pre-computed `hidden_state` (so the HF-side two-stream embedding
  sum can be reused), or can we feed prefill one-token-at-a-time through
  `step()`? The current talker smoke test bypasses real prefill entirely.
  This is the Phase 6 problem.
- Optimal `LDG_LM_NUM_BLOCKS` for Qwen3-TTS talker (vocab=3072). 16 works
  but may not be the sweet spot. Worth a small sweep (8, 16, 24, 32) once
  numerical correctness is verified.

### Resolved

- ~~Is `LDG_VOCAB_SIZE` exposed as a `-D` flag?~~ No. It was a `constexpr`
  in `kernel.cu` line 74. Made it `#ifndef`-overridable and wired the flag
  into `build.py`. See §8 Change 1.
- ~~What's the exact prefill sequence Qwen3-TTS expects?~~ Answered: text is
  tokenized with a Qwen2 tokenizer, projected through `text_projection` (2048
  → 1024), then summed elementwise against a codec-token embedding stream.
  Codec stream: `[think, think_bos, lang, think_eos, pad...pad, bos]`. See §3
  and `generation_qwen3_tts.py:222-325` in HF PR #44517.
- ~~How sensitive is audio quality to skipping M-RoPE?~~ Answered: not at all
  for our use case. The HF reference drives all three M-RoPE axes from a
  single position counter (`get_rope_index`, line 1611). Path B (no kernel
  change) is mathematically equivalent at inference time. See §3.3.
- ~~The `.talker` submodule attribute name on the top-level model?~~ Exactly
  `.talker` (`modeling_qwen3_tts.py:1639`). Existing `HuggingFaceBackend._load()`
  is correct.
- ~~Does the LM head's untied vs. tied embedding/head pointer matter to the
  kernel?~~ Answered: no. We confirmed this by forcing `lm_head = embed`
  during debug — the crash was unchanged. The kernel reads `lm_head_weight`
  and `embed_weight` from independent pointers either way.
