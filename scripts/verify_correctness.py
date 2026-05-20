"""Numerical correctness check: megakernel talker vs. Hugging Face reference.

Run BEFORE benchmarking. A fast wrong answer is not interesting.

    python scripts/verify_correctness.py            # default 64 steps
    QWEN3_TTS_PATH=/workspace/models/qwen3-tts python scripts/verify_correctness.py

What it does (and why it's structured this way):

  1. Build the HF reference (transformers Qwen3Model with the talker weights —
     the talker backbone is standard Qwen3; see architecture_notes §2/§11) and
     greedily decode N audio tokens from codec_bos. This is the ground truth and
     the teacher sequence.
  2. FREE the reference, then run the megakernel ALONE. The persistent decode
     kernel is non-cooperative and can stall its grid barrier if another CUDA
     model is launching kernels concurrently (see §11), so we never run the two
     models interleaved.
  3. Compare per step:
       - TEACHER-FORCED: feed both the same reference prefix → isolates per-step
         kernel correctness (the meaningful metric).
       - AUTOREGRESSIVE: each side feeds its own output → shows compounding.

The real correctness signal is the teacher-forced match. The residual mismatches
are bf16 near-ties under *greedy* repetition; the model is meant to be sampled
(generation_config: temperature 0.9, top_k 50). See architecture_notes §11.
"""

from __future__ import annotations

import logging
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), os.pardir, "src"))

from megakernel_qwen_tts.kernel_interface import get_backend
from megakernel_qwen_tts.talker_config import CODEC_BOS_ID, load_talker_dims_from_model

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("verify")

N_STEPS = int(os.environ.get("VERIFY_STEPS", "64"))
# Teacher-forced match below this fails the gate. The transformer is bit-faithful;
# the few percent of greedy near-tie flips are expected (see module docstring).
MIN_TEACHER_FORCED_FRAC = 0.85

import numpy as np  # noqa: E402


def main() -> None:
    weights = os.environ.get("QWEN3_TTS_PATH", "/workspace/models/qwen3-tts")
    dims = load_talker_dims_from_model(weights).to_kernel_config()

    # ---- 1. reference greedy sequence (ground truth + teacher tokens) ----
    logger.info("Building HF reference and decoding %d steps...", N_STEPS)
    ref = get_backend("hf", weights, dims)
    ref.reset()
    ref_seq: list[int] = []
    tok = CODEC_BOS_ID
    for _ in range(N_STEPS):
        tok = ref.step(np.array([tok], dtype=np.int64))
        ref_seq.append(tok)
    logger.info("REF : %s%s", ref_seq[:16], " ..." if N_STEPS > 16 else "")

    # ---- 2. free the reference, then run the megakernel alone ----
    del ref
    try:
        import torch

        torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass

    logger.info("Building megakernel (JIT build on first run) and decoding...")
    mk = get_backend("megakernel", weights, dims)

    mk.reset()
    tf: list[int] = []
    feed = CODEC_BOS_ID
    for i in range(N_STEPS):
        tf.append(mk.step(np.array([feed], dtype=np.int64)))
        feed = ref_seq[i]  # teacher forcing: feed the reference's token next

    mk.reset()
    au: list[int] = []
    tok = CODEC_BOS_ID
    for _ in range(N_STEPS):
        tok = mk.step(np.array([tok], dtype=np.int64))
        au.append(tok)

    logger.info("TF  : %s%s", tf[:16], " ..." if N_STEPS > 16 else "")
    logger.info("AUTO: %s%s", au[:16], " ..." if N_STEPS > 16 else "")

    tf_match = sum(a == b for a, b in zip(ref_seq, tf))
    au_match = sum(a == b for a, b in zip(ref_seq, au))
    tf_frac = tf_match / N_STEPS
    logger.info("TEACHER-FORCED match: %d/%d (%.1f%%)", tf_match, N_STEPS, 100 * tf_frac)
    logger.info("AUTOREGRESSIVE match: %d/%d (%.1f%%)", au_match, N_STEPS, 100 * au_match / N_STEPS)

    if tf_frac < MIN_TEACHER_FORCED_FRAC:
        logger.error(
            "Teacher-forced match %.1f%% < %.1f%% gate. Kernel decode is wrong.",
            100 * tf_frac, 100 * MIN_TEACHER_FORCED_FRAC,
        )
        sys.exit(1)
    logger.info("OK — megakernel matches the HF reference within tolerance.")


if __name__ == "__main__":
    main()
