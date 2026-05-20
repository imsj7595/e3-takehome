"""Standalone decode-throughput benchmark for the Qwen3-TTS talker.

    python scripts/benchmark.py --backend megakernel --steps 200 --runs 5
    python scripts/benchmark.py --backend hf        --steps 200 --runs 3

Measures the thing that actually matters and that we can report honestly: the
talker's autoregressive **decode throughput** (ms/token, tok/s) through the
`KernelBackend` interface. Correctness is gated separately by
`scripts/verify_correctness.py` (run that first).

Why decode-only and not the full TTFC/RTF here: producing a real waveform also
needs the code predictor + 12 Hz codec vocoder (stock PyTorch via `qwen-tts`);
that stack is reported in the README once wired. The talker decode is the part
the megakernel accelerates, so it's what we benchmark.

Run the megakernel as the sole active GPU resident — its persistent decode
kernel is non-cooperative (see architecture_notes §11).
"""

from __future__ import annotations

import argparse
import logging
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), os.pardir, "src"))

import numpy as np  # noqa: E402

from megakernel_qwen_tts.kernel_interface import get_backend  # noqa: E402
from megakernel_qwen_tts.talker_config import CODEC_BOS_ID, load_talker_dims_from_model  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("bench")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--backend", choices=["megakernel", "hf"], default="megakernel")
    p.add_argument("--steps", type=int, default=200, help="decode steps per timed run")
    p.add_argument("--runs", type=int, default=5)
    p.add_argument("--warmup", type=int, default=20)
    return p.parse_args()


def _sync() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except Exception:  # noqa: BLE001
        pass


def main() -> None:
    args = parse_args()
    weights = os.environ.get("QWEN3_TTS_PATH", "/workspace/models/qwen3-tts")
    dims = load_talker_dims_from_model(weights).to_kernel_config()

    backend = get_backend(args.backend, weights, dims)

    # Warmup (JIT build, lazy CUDA init, autotune).
    backend.reset()
    tok = CODEC_BOS_ID
    for _ in range(args.warmup):
        tok = backend.step(np.array([tok], dtype=np.int64))
    _sync()

    def timed_run(n: int) -> float:
        backend.reset()
        t = CODEC_BOS_ID
        _sync()
        t0 = time.perf_counter()
        for _ in range(n):
            t = backend.step(np.array([t], dtype=np.int64))
        _sync()
        return time.perf_counter() - t0

    per_tok = [timed_run(args.steps) / args.steps for _ in range(args.runs)]
    best = min(per_tok)
    med = statistics.median(per_tok)

    print("\n=== Talker decode benchmark ===")
    print(f"backend:   {args.backend}")
    print(f"steps/run: {args.steps}   runs: {args.runs}")
    print(f"median:    {med * 1e3:.3f} ms/tok   ->  {1 / med:,.0f} tok/s")
    print(f"best:      {best * 1e3:.3f} ms/tok   ->  {1 / best:,.0f} tok/s")


if __name__ == "__main__":
    main()
