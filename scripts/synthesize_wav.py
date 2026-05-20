"""Offline text -> WAV synthesis (no mic), with RTF, via the qwen-tts codec stack.

    python scripts/synthesize_wav.py --text "Hello there." --out /workspace/out.wav

This is the headless way to actually *hear* the TTS and measure real-audio perf
without a microphone or STT/LLM keys. It uses the official Qwen3-TTS reference
codec path (talker + code predictor + 12 Hz vocoder); the megakernel accelerates
the talker stage specifically (verified separately by verify_correctness.py /
benchmark.py). See README "Performance Report" for the stage decomposition —
the code predictor + vocoder dominate end-to-end RTF, not the talker.

Play the result in Jupyter (port 8080 on this box):
    from IPython.display import Audio; Audio('/workspace/out.wav')

Requires: pip install qwen-tts  (transformers==4.57.3 + matched torchaudio).
The 0.6B-Base checkpoint only does voice cloning, so it needs a short reference
clip + transcript (defaults to the one from the model card).
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import soundfile as sf
import torch

DEFAULT_REF_AUDIO = "https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen3-TTS-Repo/clone.wav"
DEFAULT_REF_TEXT = (
    "Okay. Yeah. I resent you. I love you. I respect you. But you know what? "
    "You blew it! And thanks to you."
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="/workspace/models/qwen3-tts")
    p.add_argument("--text", default="Hello! This was synthesized on an RTX 5090 with the megakernel Qwen3-TTS pipeline.")
    p.add_argument("--out", default="/workspace/out.wav")
    p.add_argument("--language", default="English")
    p.add_argument("--ref-audio", default=DEFAULT_REF_AUDIO)
    p.add_argument("--ref-text", default=DEFAULT_REF_TEXT)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    torch.set_grad_enabled(False)
    from qwen_tts import Qwen3TTSModel

    t0 = time.perf_counter()
    model = Qwen3TTSModel.from_pretrained(args.model, dtype=torch.bfloat16, device_map="cuda")
    print(f"model loaded in {time.perf_counter() - t0:.1f}s", flush=True)

    # Warmup so the timed run excludes lazy CUDA init / autotune.
    model.generate_voice_clone(text="Warm up.", language=args.language,
                               ref_audio=args.ref_audio, ref_text=args.ref_text)
    torch.cuda.synchronize()

    t1 = time.perf_counter()
    wavs, sr = model.generate_voice_clone(text=args.text, language=args.language,
                                          ref_audio=args.ref_audio, ref_text=args.ref_text)
    torch.cuda.synchronize()
    synth_s = time.perf_counter() - t1

    audio = wavs[0] if isinstance(wavs, (list, tuple)) else wavs
    if isinstance(audio, torch.Tensor):
        audio = audio.detach().to(torch.float32).cpu().numpy()
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    sf.write(args.out, audio, sr)

    dur = len(audio) / sr
    print("\n=== text -> WAV ===")
    print(f"sample_rate:     {sr} Hz")
    print(f"audio duration:  {dur:.2f} s")
    print(f"synth wall time: {synth_s:.2f} s")
    print(f"RTF:             {synth_s / dur:.3f}   (reference codec path, eager)")
    print(f"RMS / peak:      {np.sqrt(np.mean(audio**2)):.4f} / {np.max(np.abs(audio)):.4f}")
    print(f"written:         {args.out}")
    print(f"play in Jupyter: from IPython.display import Audio; Audio('{args.out}')")


if __name__ == "__main__":
    main()
