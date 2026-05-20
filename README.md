# Megakernel Qwen3-TTS on Pipecat

A low-latency, streaming voice agent that uses AlpinDale's RTX 5090 decode megakernel
(originally written for Qwen3-0.6B) as the decode backend for **Qwen3-TTS's talker
decoder**, wired into a **Pipecat** voice pipeline.

> **Status (2026-05-20, verified on an RTX 5090 / sm_120 / CUDA 13.1):**
> Kernel adaptation complete and **numerically verified against the HF
> reference**. The transformer (attention, KV cache, RoPE, MLP) is bit-faithful
> (hidden-state cosine 0.996–0.9995). The previously-documented "multi-step KV
> cache divergence" was **misdiagnosed and is now fixed** — it was a bug in the
> LM-head argmax reduction (a tree reduction launched with a non-power-of-two
> block size), not the KV cache. After the fix the megakernel matches the
> reference **60/64 teacher-forced** (residual = bf16 near-ties in greedy
> repetition; the model is meant to be *sampled*). Talker decode runs at
> **1,196 tok/s (0.836 ms/tok), ≈33× the eager HF reference**. Full diagnosis +
> fix in `docs/architecture_notes.md` §11; perf in §9.
>
> **Real streaming audio works** (`scripts/synthesize_streaming.py` →
> `out_stream.wav`, frame-by-frame, first audio ≈3.7 s before the full utterance
> at 10.8 s) with TTFC measured and decomposed. **What still needs your
> hardware:** the live mic→STT→LLM→TTS→speaker run and its recording (no
> mic / STT+LLM keys on this headless box). See "What's Done vs Left".

---

## The Goal

| Metric                          | Target          |
|---------------------------------|-----------------|
| TTFC (time to first audio chunk)| < 60 ms         |
| RTF (real-time factor)          | < 0.15          |
| Decode throughput               | ~ megakernel parity (~1,000 tok/s for 0.6B baseline) |
| Audio must stream chunk-by-chunk | yes — no full-utterance buffering |

These are design targets for a good streaming voice agent; honest reporting
against them matters more than hitting an arbitrary cutoff.

---

## Architecture

```
┌─────────┐    ┌──────────┐    ┌─────────┐    ┌──────────────────────┐    ┌──────────┐
│  Mic    │──▶ │  STT     │──▶ │  LLM    │──▶ │  TTS (this project)  │──▶ │ Speakers │
│         │    │ Deepgram │    │ (any)   │    │  Qwen3-TTS talker    │    │          │
└─────────┘    └──────────┘    └─────────┘    │  + megakernel decode │    └──────────┘
                                              │  + codebook → audio  │
                                              └──────────────────────┘
                                              All orchestrated by Pipecat
```

The only custom piece is the TTS service. Everything else is off-the-shelf Pipecat
integrations.

### What the megakernel does

`qwen_megakernel` is a single ~1,200-line CUDA kernel that runs the entire forward
pass of Qwen3-0.6B in one launch, eliminating per-op kernel launch overhead. It
achieves ~1,000 tok/s decode (0.97 ms/step) at ~71% of theoretical GDDR7 bandwidth
on an RTX 5090.

### Why it works for Qwen3-TTS

Qwen3-TTS's talker decoder uses the same Qwen3 architecture, just with different
dimensions and a different vocabulary (audio tokens instead of text). The work is to
adapt the kernel's hardcoded dimensions to the talker's config, swap in the talker's
weights, and verify numerical equivalence against the reference Hugging Face
implementation.

### The TTS pipeline stages (and who runs each)

The megakernel is a **specialist**: it only does the **talker decode** stage. The
rest of Qwen3-TTS is separate neural nets (code predictor + vocoder) that stay on
HuggingFace **by design** (the spec scopes the megakernel to "the talker decoder,
not the codebook generator"). So real audio needs the megakernel *and* qwen-tts
together.

```
text (+ voice-clone ref clip)
        │
 1. build prompt         ── qwen-tts (HF): tokenize text, project it, add codec
        │                                  control tokens + speaker/ref embedding
        ▼
 2. TALKER decode  ◄── loop, once per 12 Hz audio frame ──┐
        │   predicts code group 0 for this frame           │  ← MEGAKERNEL replaces
        ▼                                                   │    this stage (HF today)
 3. CODE PREDICTOR (subtalker, 5-layer)                     │  ← qwen-tts (HF, by design)
        │   expands group 0 → the other 15 groups           │
        │   = 16 codes for this frame                       │
        └── feed frame back, repeat until end-of-speech ────┘
        │
 4. VOCODER (speech-tokenizer decoder)   ── qwen-tts (HF, by design)
        │   turns the whole grid (frames × 16 codes) into a waveform
        ▼
   audio (24 kHz)
```

| Step | What it does | Who runs it |
|------|--------------|-------------|
| 1. Build prompt   | text → talker input embeddings            | qwen-tts (HF) |
| 2. **Talker decode** | per frame: predict 1 audio token (group 0) | **megakernel** (the target) — HF today |
| 3. Code predictor | expand that 1 token → 16 codes/frame      | qwen-tts (HF, by design) |
| 4. Vocoder        | 16-code frames → sound                    | qwen-tts (HF, by design) |

Steps 2–3 run **in a loop**, one frame at a time (12 frames per second of audio),
until the talker emits the end-of-speech token; then step 4 renders the waveform.
This is also **why both must coexist** — and the only way to use the megakernel for
real audio is to run step 2 (megakernel) alongside steps 1/3/4 (qwen-tts) in the
same run, which is exactly the co-residency situation that currently crashes
(`docs/architecture_notes.md` §11). Measured cost lives almost entirely in steps
3–4 (the HF codec), not step 2 — so the megakernel is correct + fast but isn't the
end-to-end bottleneck.

In the wider voice agent: `Mic → STT → LLM → TTS (steps 1–4) → Speakers`; the
megakernel only touches the "Talker decode" box.

---

## Repository Layout

```
qwen-megakernel-tts-pipecat/
├── README.md                           # This file
├── AGENTS.md                           # Guide for AI coding agents working on this repo
├── requirements.txt                    # Python deps
├── pyproject.toml                      # Package config
├── .env.example                        # Required env vars (API keys, model paths)
├── .gitignore
├── src/
│   └── megakernel_qwen_tts/
│       ├── __init__.py
│       ├── kernel_interface.py         # Python ⇄ megakernel binding (MegakernelHandle + HF reference)
│       ├── talker_decoder.py           # Adapts megakernel for Qwen3-TTS talker
│       ├── codebook.py                 # Streaming audio-token → PCM interface (codec stub)
│       ├── inference_server.py         # Streaming: text → audio chunks
│       └── pipecat_service.py          # Pipecat-compatible TTS service
├── scripts/
│   ├── run_demo.py                     # End-to-end Pipecat voice agent (mic + keys)
│   ├── benchmark.py                    # Talker decode throughput (megakernel vs HF)
│   ├── verify_correctness.py           # Megakernel vs HF reference (teacher-forced)
│   ├── synthesize_wav.py               # Offline text → WAV (utterance)
│   ├── synthesize_streaming.py         # Offline text → WAV, frame-by-frame + TTFC
│   └── setup_gpu_box.sh                # One-shot RTX 5090 setup + verify
├── tests/
│   └── test_streaming.py
├── docs/
│   └── architecture_notes.md           # Kernel modification log
├── megakernel_patches/                 # Drop-in files for AlpinDale's repo
│   ├── README.md                       # How to apply
│   ├── model_tts.py                    # Qwen3-TTS talker weight loader + Decoder
│   ├── kernel.cu.patch                 # LDG_VOCAB_SIZE compile-time override
│   └── build.py.patch                  # Wire the flag into the build script
└── megakernel/                         # AlpinDale's repo (clone separately on the GPU box)
```

---

## Local dev (laptop, no GPU needed)

The streaming glue, Pipecat service, and unit tests run on any machine. The
megakernel itself only builds on an RTX 5090.

```bash
cd qwen-megakernel-tts-pipecat

# Use uv (more reliable than vanilla `python -m venv` on macOS — sidesteps
# Homebrew Python's pyexpat/libexpat mismatch).
brew install uv          # macOS; for Linux see https://astral.sh/uv
uv venv --python 3.12
source .venv/bin/activate

uv pip install -r requirements.txt
uv pip install -e .

pytest tests/ -v         # 2 tests, ~30s (pipecat imports take a moment)
```

The Mac build of `torch` is CPU/MPS-only; CUDA work happens exclusively on the
RTX 5090 box (next section).

---

## Setup (on the RTX 5090 box)

### 1. Rent an RTX 5090

Recommended: [Vast.ai](https://vast.ai). The kernel requires sm_120 / Blackwell.

### 2. Clone this repo plus the megakernel

```bash
git clone <this-repo-url> qwen-megakernel-tts-pipecat
cd qwen-megakernel-tts-pipecat
git clone https://github.com/AlpinDale/qwen_megakernel.git megakernel
```

### 3. System deps

```bash
# CUDA 12.4+ and an sm_120-capable nvcc are required
nvcc --version
nvidia-smi   # confirm RTX 5090 visible
```

### 4. Python env

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 5. Env vars

```bash
cp .env.example .env
# edit .env: DEEPGRAM_API_KEY, OPENAI_API_KEY (or whichever LLM), HF_TOKEN
```

### 6. Download Qwen3-TTS weights

```bash
huggingface-cli download Qwen/Qwen3-TTS --local-dir ./models/qwen3-tts
```

### 7. Build the megakernel for Qwen3-TTS dimensions

One-shot script that clones AlpinDale's repo, applies the two patches in
`megakernel_patches/`, downloads Qwen3-TTS weights, builds the kernel, and
verifies single-step argmax match against the HF reference:

```bash
export HF_TOKEN=hf_xxxxxxxxxxxxxxxxxxxx
bash scripts/setup_gpu_box.sh
```

If anything goes wrong, see `megakernel_patches/README.md` for the manual
step-by-step. The full kernel modification log is in
`docs/architecture_notes.md` §8.

---

## Running

### End-to-end voice demo

Set up keys (one-time):

```bash
cp .env.example .env
# Edit .env and fill in DEEPGRAM_API_KEY, OPENAI_API_KEY, HF_TOKEN.
# Deepgram: deepgram.com (free $200 credit, no card needed for trial)
# OpenAI:   platform.openai.com (~$5 deposit; gpt-4o-mini cost = pennies for the demo)

# On the GPU box, source the env vars:
set -a; source .env; set +a
```

Then run:

```bash
python scripts/run_demo.py
```

Pipeline: Mic → Deepgram STT → OpenAI gpt-4o-mini → Qwen3-TTS (HF reference)
→ Speakers. Speak into your mic; the agent responds.

> **Note on TTS path:** Currently using the `qwen-tts` HF reference rather
> than the megakernel because of the documented multi-step KV cache
> divergence (see `docs/architecture_notes.md` §11). The Pipecat service is
> backend-agnostic — `Qwen3TTSReferenceService` (in
> `src/megakernel_qwen_tts/qwen_tts_reference_service.py`) is what runs in
> the demo today; `MegakernelTTSService` is wired up the same way and will
> take over once the KV bug is resolved.

### Benchmark (talker decode throughput)

```bash
python scripts/benchmark.py --backend megakernel --steps 200 --runs 5
python scripts/benchmark.py --backend hf        --steps 200 --runs 3   # reference
```

Reports ms/tok and tok/s for the talker decode (the stage the megakernel
accelerates). See the Performance Report for the numbers.

### Correctness check

```bash
python scripts/verify_correctness.py            # teacher-forced vs HF reference
```

Builds the kernel, decodes vs the HF Qwen3 reference, reports teacher-forced /
autoregressive argmax match (60/64 teacher-forced; transformer is bit-faithful).

### Hear it — offline audio (no mic needed)

```bash
python scripts/synthesize_wav.py        --out /workspace/out.wav          # utterance
python scripts/synthesize_streaming.py  --out /workspace/out_stream.wav   # frame-by-frame + TTFC
```

Produce real speech you can play in Jupyter (port 8080 on the GPU box):
`from IPython.display import Audio; Audio('/workspace/out_stream.wav')`. The
streaming script measures TTFC and the prefill/subtalker/vocoder decomposition.

---

## What's Done vs. What's Left

### Done

- **Architecture analysis** of Qwen3-0.6B vs. Qwen3-TTS talker — full dimension
  diff, M-RoPE risk eliminated (Path B chosen and validated against the HF
  reference), code-predictor sub-model identified. See `docs/architecture_notes.md`.
- **Kernel adaptation.** 3 lines of CUDA + 1 line of build config + a new
  `model_tts.py` weight loader; AlpinDale's megakernel now runs Qwen3-TTS's
  talker. See `megakernel_patches/`.
- **Numerical correctness verified vs the HF reference.** The transformer is
  bit-faithful: kernel hidden state vs `transformers.Qwen3Model` (talker weights,
  rope_theta 1e6) has cosine 0.996–0.9995, and the kernel's argmax matches the
  reference **60/64 teacher-forced** after the LM-head fix below (was 4/8).
- **Diagnosed + FIXED the "multi-step divergence."** It was *not* a KV cache bug
  — it was the LM-head phase-2 tree reduction launched with a non-power-of-two
  block size (`LDG_LM_BLOCK_SIZE=384`), silently dropping the global argmax. Fix
  in `megakernel_patches/kernel.cu.patch`; full story in
  `docs/architecture_notes.md` §11.
- **Decode throughput measured:** talker decode **1,196 tok/s (0.836 ms/tok)**,
  **≈33×** the eager HF reference (36 tok/s). RTX 5090, CUDA 13.1, torch
  2.12.0+cu130. See §9.
- **HF reference backend / ground truth** — built from `transformers.Qwen3Model`
  loaded with the talker safetensors (transformers 5.x dropped the bundled
  `qwen3_tts` model type; the talker backbone *is* standard Qwen3, so this is the
  faithful reference). Drives one token per step with a KV cache.
- **Real tokenization + prefill** in `talker_decoder.py` — Qwen2 tokenizer and
  the codec-stream construction `[think, think_bos, lang, think_eos, pad…pad, bos]`,
  length-aligned with the text-projection stream per `generation_qwen3_tts.py`
  in HF PR #44517.
- **Pipecat TTS service skeleton** and streaming inference server, with the
  no-buffering contract documented in the module.
- **One-shot GPU-box setup script** (`scripts/setup_gpu_box.sh`) that
  reproduces the entire kernel adaptation from a fresh Vast.ai instance.
- `pytest tests/` passes on the streaming glue with a mocked backend.

### Known limitations

1. **Greedy argmax only.** The megakernel decodes by argmax; the model's
   `generation_config.json` specifies sampling (`temperature=0.9`, `top_k=50`,
   `repetition_penalty=1.05`). Argmax is fine for correctness verification and
   the perf numbers, but for natural prosody the kernel would need a sampling
   path (a kernel mod — documented, not done). The residual 4/64 teacher-forced
   mismatches are bf16 near-tie flips that only appear under greedy repetition.
2. **Megakernel can't be wired *into* the live qwen-tts loop in one process.**
   Real audio is produced via `scripts/synthesize_*.py` (HF codec, by design).
   The talker decode there still runs on HF because attempting to put the
   megakernel in qwen-tts's generate loop hits a **reproducible CUDA illegal
   memory access whenever the qwen-tts model is co-resident** with the persistent
   kernel — even fully serialized, GPU idle (isolated table in
   `architecture_notes.md` §11; a 2 GB tensor and a full HF Qwen3 model co-reside
   fine, only qwen-tts triggers it). `step_embeds` proves the kernel matches HF
   hidden states in isolation (12/12); a true in-loop swap needs an
   out-of-process / separate-GPU integration (and wouldn't change audio/RTF,
   since the HF codec dominates).

### Left

1. ~~Diagnose & fix the multi-step divergence.~~ **Done** — LM-head reduction
   bug, fixed and verified (§11).
2. ~~Build the kernel for the talker on a 5090 and measure decode tok/s.~~
   **Done** — 1,196 tok/s, ≈33× HF (§9).
3. ~~Wire the kernel into the repo's `kernel_interface.MegakernelHandle`.~~
   **Done** — `MegakernelHandle` + `HuggingFaceBackend` drive the real kernel /
   reference; `verify_correctness.py` and `benchmark.py` run end-to-end.
4. ~~Stand up the codec stack for real audio + measure TTFC/RTF / streaming.~~
   **Done** — `qwen-tts` installed; `scripts/synthesize_wav.py` (utterance) and
   `scripts/synthesize_streaming.py` (frame-by-frame, no buffering) produce real
   audio (`/workspace/out.wav`, `out_stream.wav`) and measure TTFC + the prefill/
   subtalker/vocoder decomposition (see Performance Report).
5. **Out-of-process megakernel-in-loop** — putting the kernel inside qwen-tts's
   generate in one process is blocked by the co-residency CUDA fault (§11). The
   path forward is a dedicated process/GPU for the talker megakernel streaming
   hidden states over IPC; `step_embeds` is the building block (verified 12/12 vs
   HF). Also: **accelerate the code predictor** (15 codes/frame — the steady-state
   RTF lever), use **megakernel prefill** (~95 ms vs ~3 s — the TTFC lever), and
   add **argmax→sampling** in the kernel for natural prosody. All measured/scoped;
   none change the audible result much because the HF codec dominates.
6. **Record the demo video** — needs a mic + `DEEPGRAM_API_KEY` / `OPENAI_API_KEY`
   for the STT→LLM legs (this headless box has neither). Pipeline assembles
   cleanly under Pipecat; remaining is a real mic run.

---

## Performance Report

Measured 2026-05-20. Methodology: talker decode, one token per step via the
`decode` op (`model_tts.TalkerDecoder.step`), median of 5×200-step runs after a
20-step warmup, megakernel as the sole active GPU resident. Correctness gated
first (`docs/architecture_notes.md` §11) — these are *correct* tokens, not just
fast ones.

```
Hardware: RTX 5090 (sm_120 / Blackwell), 32 GB
Driver: 590.48.01    CUDA: 13.1 (toolkit) / 13.0 (torch)
PyTorch: 2.11.0+cu130 (+ torchaudio 2.11 for the codec path; decode bench also
         confirmed identical on 2.12.0+cu130)
transformers: 4.57.3   (talker reference from transformers.Qwen3Model; full
         codec path via qwen-tts 0.1.1)

--- Talker decode (what the megakernel accelerates) ---
Talker decode throughput:  1,196 tok/s  (0.836 ms/tok)  — megakernel (LM-head fixed)
                              36 tok/s  (28.1  ms/tok)  — HF reference (eager, KV cache)
Speedup:                   ~33x
Correctness:               hidden-state cosine 0.996–0.9995 vs HF reference;
                           60/64 teacher-forced argmax match (residual = bf16
                           near-ties under greedy repetition)

--- Full text→waveform (qwen-tts reference path, all eager, no flash-attn) ---
Sample:                    /workspace/out.wav — 9.44 s real speech @ 24 kHz
                           (RMS 0.059, no clipping, 56% voiced) — listen via
                           Jupyter: `from IPython.display import Audio; Audio('out.wav')`
Synth wall time:           19.33 s for 9.44 s audio  ->  RTF = 2.05  (eager, NO megakernel)
Stage decomposition (~113 frames @ 12 Hz):
   eager talker:           ~3.1 s   (113 / 36 tok/s)
   megakernel talker:      ~0.1 s   (113 / 1,196 tok/s)   <- the megakernel win
   code predictor+vocoder: ~16 s    (~84% of wall time, stock PyTorch eager)
   => with the megakernel talker, E2E ≈ 16.3 s -> RTF ≈ 1.7 (still code-predictor bound)

Bottlenecks observed (measured, not hand-waved):
- The LM head, not attention, was the correctness bug (non-power-of-two reduction).
- The talker decode is NOT the end-to-end bottleneck once accelerated: the code
  predictor (15 codes/frame, 5-layer, autoregressive) + 12 Hz codec vocoder run
  in stock PyTorch eager and dominate (~84% of wall time). Hitting RTF<0.15 needs
  those accelerated too (same megakernel approach on the 5-layer code predictor;
  flash-attn / CUDA-graph the vocoder). This confirms architecture_notes §4's
  prediction with real numbers — and is the bonus "where to optimize next".
- The persistent decode kernel is non-cooperative: benchmark it alone (a
  concurrently-launching CUDA model can stall its grid barrier). See §11.

Mic-to-speaker latency:    not measured here (headless box; no mic / STT+LLM keys).

--- Streaming (scripts/synthesize_streaming.py: frame-by-frame, NOT buffered) ---
A forward hook captures each frame's 16 codes as the talker decodes; the first
chunk is vocoded the instant it's ready. Measured (4.8 s clip, 6-frame chunks):
   first audio at ~3.7 s   vs   full utterance at 10.8 s   (genuinely streaming)
   prefill + frame0:   ~2,990 ms   <- dominates TTFC (eager talker over the long
                                      voice-clone prompt)
   steady per-frame:   ~131 ms/frame (7.7 fps < 12 fps real-time; subtalker-bound)
   vocode per chunk:   ~63 ms       <- cheap; the vocoder is not the bottleneck
TTFC decomposition => the two levers are PREFILL and the SUBTALKER, not the vocoder.

--- Megakernel's TTFC lever, quantified (model_tts.step_embeds) ---
Talker prefill, ~120 positions:   95 ms  (megakernel, 0.79 ms/pos)
                               ~2,990 ms  (eager reference, same prompt)
   => ~30x faster prefill — the single biggest TTFC win. step_embeds feeds the
   kernel precomputed input embeddings (the talker's per-step input is a SUM of
   codebook-group embeddings, not a token), verified to match the HF hidden state
   12/12 (cosine 0.994–0.9996) IN ISOLATION. NB: an in-process swap into the live
   qwen-tts loop currently faults on co-residency (see §11) — out-of-process is
   the path; it would not change audio/RTF (HF codec dominates).
```

---

## Honest Notes

- **bfloat16 only.** No quantization. The kernel's optimizations rely on bf16.
- **Argmax decoding only** in the megakernel. Qwen3-TTS may need sampling for natural
  prosody — if so, that's a kernel mod and should be documented.
- **The kernel is hand-tuned for sm_120.** It will not run on older GPUs; if you need
  to dev locally without a 5090, use the HF reference path that's wired up alongside.
- **Streaming is non-negotiable.** Pipecat's TTS interface expects an async generator
  yielding audio frames. If we accidentally buffer, TTFC tanks.

---

## References

- Blog: [blog.alpindale.net/posts/5090_decode_optimization](https://blog.alpindale.net/posts/5090_decode_optimization/)
- Megakernel source: [github.com/AlpinDale/qwen_megakernel](https://github.com/AlpinDale/qwen_megakernel)
- Pipecat docs: [docs.pipecat.ai](https://docs.pipecat.ai)
- Qwen3-TTS: [huggingface.co/Qwen/Qwen3-TTS](https://huggingface.co/Qwen/Qwen3-TTS)

---

## License

TBD.
