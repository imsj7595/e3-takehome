# AGENTS.md — Guide for AI Coding Agents

This file orients an AI coding agent (Claude Code, Codex, Cursor, etc.) working on
this repository. Read this first.

---

## Project in One Paragraph

We are wiring AlpinDale's CUDA decode megakernel (originally tuned for Qwen3-0.6B on
an RTX 5090) to serve as the decode backend for **Qwen3-TTS's talker decoder**, then
streaming that into a **Pipecat** voice pipeline. The megakernel is the speed
weapon; everything else is plumbing. The "right answer" is fast, streaming, and
numerically faithful to the Hugging Face reference implementation.

Read `README.md` for full context before touching code.

---

## Where the Real Work Is

90% of the engineering effort is in **three** files:

1. **`megakernel/`** (cloned separately on the GPU box) — the CUDA kernel. You will
   patch dimensions and weight loading to match Qwen3-TTS's talker config. This is
   C++/CUDA, not Python.
2. **`src/megakernel_qwen_tts/kernel_interface.py`** — the Python ⇄ C++/CUDA binding.
   This is the contract between the kernel and everything else. Keep it small and
   well-typed.
3. **`src/megakernel_qwen_tts/inference_server.py`** — the streaming inference loop.
   Yields audio chunks as the kernel produces tokens and the codebook decodes them.
   Streaming correctness lives or dies here.

Everything else (Pipecat service, demo script, benchmarks) is supporting structure
and should require minimal modification.

---

## Hard Rules

Do **not** violate these without flagging the user first:

1. **No quantization.** The megakernel is bf16-only and its optimizations depend on
   it. Adding int8/int4 means rewriting kernel internals — out of scope.
2. **No buffering.** Pipecat expects an async generator of audio frames. If you find
   yourself collecting everything into a list before yielding, stop. That breaks the
   TTFC target and the entire premise of the project.
3. **The codebook generator stays untouched.** Use Qwen3-TTS's existing implementation
   from Hugging Face as-is. The megakernel only replaces the **talker decoder** stage.
4. **Numerical correctness gates performance work.** Before benchmarking, run
   `scripts/verify_correctness.py` and confirm the kernel matches the HF reference
   on a fixed input (up to bf16 noise — see `verify_correctness.py` for the tolerance
   threshold). Fast wrong answers are not interesting.
5. **Document every kernel modification** in `docs/architecture_notes.md` with a
   one-line "why." It keeps the kernel work auditable.

---

## Workflow

When you take on a task, follow this loop:

1. **Read.** README.md, AGENTS.md, the file you're about to edit, and any neighbors
   it imports from. Read before writing.
2. **Plan.** State your approach in one paragraph before changing code. If the plan
   is non-obvious, ask the user.
3. **Diff small.** One concern per change. Don't bundle dimension patches with
   refactors.
4. **Verify.**
   - For kernel changes: rebuild + run `scripts/verify_correctness.py`.
   - For Python changes: `pytest tests/`.
   - For perf claims: `scripts/benchmark.py` with at least 20 iterations, report p50
     and p95.
5. **Update docs.** If you changed kernel internals, update
   `docs/architecture_notes.md`. If you changed how to run things, update
   `README.md`.

---

## Architectural Boundaries

```
Pipecat pipeline (run_demo.py)
        │
        │   calls
        ▼
pipecat_service.py        ← Pipecat-side adapter; pure async glue, no model logic
        │
        │   calls
        ▼
inference_server.py       ← Owns the streaming loop. text in → audio chunks out
        │                   Owns chunking strategy and pipeline assembly.
        │
        ├──▶ talker_decoder.py   ← Generates audio tokens via the megakernel
        │           │
        │           └──▶ kernel_interface.py   ← Python ⇄ CUDA boundary (the ONLY
        │                                        place we touch the C++ side)
        │
        └──▶ codebook.py         ← Audio tokens → waveform (HF code, untouched)
```

Respect these boundaries. If `pipecat_service.py` starts importing `kernel_interface`
directly, you've leaked. The whole point of the layering is that we can swap the
megakernel for the HF reference without touching Pipecat — useful for dev on machines
without an RTX 5090.

---

## Dev Without a 5090

Until you're on the GPU box, you can:

- Edit and lint Python code locally.
- Run unit tests that mock `kernel_interface` (`pytest tests/` should pass without
  CUDA).
- Use `inference_server.py`'s `--backend hf` flag to run the slow HF reference path
  end-to-end. This validates the Pipecat wiring but doesn't hit perf targets.

When you have access to the 5090:

- Build the kernel.
- Run `verify_correctness.py` first. **Do not benchmark until this passes.**
- Run `benchmark.py`. Record numbers.
- Run `run_demo.py`. Talk to the agent. Record video.

---

## What "Done" Looks Like

The project is ready when:

- [ ] `pytest tests/` passes.
- [ ] `verify_correctness.py` passes against the HF reference.
- [ ] `benchmark.py` reports TTFC < 60ms and RTF < 0.15 (or a written explanation of
      the gap).
- [ ] `run_demo.py` runs a full voice conversation end-to-end on an RTX 5090.
- [ ] Demo video recorded.
- [ ] README "What's Done vs. Left" section updated — left side full, right side
      empty.
- [ ] `docs/architecture_notes.md` documents every kernel change and the dimension
      diff between Qwen3-0.6B and Qwen3-TTS talker.
- [ ] Performance Reporting Template in README is filled in.

---

## Style Notes

- **Python:** target 3.11. Type-annotate public functions. Prefer `asyncio` for
  Pipecat-facing code (Pipecat is async). Use `pydantic` for config.
- **Logging:** use the `logging` module, not `print`. The benchmark and demo scripts
  rely on structured log lines for parsing.
- **Comments:** explain *why*, not *what*. The kernel-adjacent code is the
  subtlest — over-explain there.
- **No premature abstraction.** This is a focused project, not a platform. Direct,
  concrete, readable beats clever.

---

## Anti-Patterns to Avoid

- **Buffering audio.** Already mentioned, but it's the #1 way to silently fail this
  project. If your TTFC is over 200ms, suspect buffering first.
- **Mocking the kernel in correctness tests.** Correctness tests must run the real
  kernel against the real HF reference. Mocks are fine in unit tests of the streaming
  glue.
- **"It works on my machine" perf numbers.** Always report which Vast.ai instance
  type, driver version, CUDA version, and PyTorch version. Repro details matter more
  than the headline number.
- **Sneaking in quantization to hit perf.** Out of scope (bf16-only kernel).
- **Over-engineering Pipecat config.** The minimum viable pipeline (STT → LLM → TTS)
  is the goal. Don't add VAD tuning, custom turn detection, etc. unless it
  affects the perf number you're measuring.

---

## Quick Commands

```bash
# Local dev (no GPU required)
pytest tests/
ruff check src/

# On the 5090 box
python scripts/verify_correctness.py
python scripts/benchmark.py --iterations 50
python scripts/run_demo.py
```

---

## When in Doubt

- The targets are *reference benchmarks, not pass/fail*. Honest reporting
  beats hitting an arbitrary cutoff.
- Favor the simplest integration that meets the targets. If a path requires deep
  CUDA debugging, step back and check whether there's a simpler one.
