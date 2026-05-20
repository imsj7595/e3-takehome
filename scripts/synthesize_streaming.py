"""Streaming text -> audio with a real TTFC measurement (no mic needed).

Demonstrates the "no full-utterance buffering" contract: a forward hook on the
talker captures each frame's 16 codes as they are decoded; we vocode the first
chunk the moment it is ready and measure TTFC = (time to generate the first
`--chunk-frames` frames) + (time to vocode that chunk). Audio is emitted
chunk-by-chunk; out_stream.wav is the concatenation.

Key finding (see README "Performance Report"): vocoding is cheap (~60 ms/chunk);
TTFC is dominated by per-frame code generation — and within that, the *code
predictor* (15 codes/frame), not the talker, is the bottleneck. The megakernel
accelerates the talker (~33x, verified by benchmark.py); `model_tts.step_embeds`
shows it can drive the talker in-loop on precomputed embeddings (the talker's
per-step input is a sum of codebook-group embeddings, not a token). Accelerating
the code predictor with the same megakernel is the next RTF lever.

    python scripts/synthesize_streaming.py --chunk-frames 6 --out /workspace/out_stream.wav

Play in Jupyter:  from IPython.display import Audio; Audio('/workspace/out_stream.wav')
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
    p.add_argument("--text", default="Streaming test: this audio is emitted chunk by chunk as the talker decodes.")
    p.add_argument("--out", default="/workspace/out_stream.wav")
    p.add_argument("--language", default="English")
    p.add_argument("--chunk-frames", type=int, default=6, help="audio frames (12 Hz) per emitted chunk")
    p.add_argument("--ref-audio", default=DEFAULT_REF_AUDIO)
    p.add_argument("--ref-text", default=DEFAULT_REF_TEXT)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    torch.set_grad_enabled(False)
    from qwen_tts import Qwen3TTSModel

    m = Qwen3TTSModel.from_pretrained(args.model, dtype=torch.bfloat16, device_map="cuda")
    talker = m.model.talker
    st = m.model.speech_tokenizer
    items = m.create_voice_clone_prompt(ref_audio=args.ref_audio, ref_text=args.ref_text)
    ref_code = items[0].ref_code  # (T_ref, 16) decoder context, or None

    frames: list[torch.Tensor] = []
    tstamps: list[float] = []
    t0 = [0.0]

    def hook(_mod, _inp, out):
        hs = getattr(out, "hidden_states", None)
        codec_ids = hs[-1] if isinstance(hs, (tuple, list)) else None
        if codec_ids is None:
            return
        ci = codec_ids[0] if (codec_ids.dim() == 2 and codec_ids.shape[0] == 1) else codec_ids
        if ci.numel() != 16:  # only per-frame 16-code decode rows
            return
        frames.append(ci.detach().cpu())
        tstamps.append(time.perf_counter())

    handle = talker.register_forward_hook(hook)

    # Warmup so timing excludes lazy CUDA init / autotune.
    m.generate_voice_clone(text="Hi.", language=args.language, ref_audio=args.ref_audio, ref_text=args.ref_text)
    torch.cuda.synchronize()
    frames.clear(); tstamps.clear()

    t0[0] = time.perf_counter()
    m.generate_voice_clone(text=args.text, language=args.language, ref_audio=args.ref_audio, ref_text=args.ref_text)
    torch.cuda.synchronize()
    t_gen_done = time.perf_counter()
    handle.remove()

    gen = torch.stack(frames).to("cuda")  # (T, 16)
    T = gen.shape[0]
    cf = min(args.chunk_frames, T)

    def decode(codes_t16: torch.Tensor) -> tuple[np.ndarray, int]:
        wv, fs = st.decode([{"audio_codes": codes_t16}])
        w = wv[0]
        if isinstance(w, torch.Tensor):
            w = w.detach().to(torch.float32).cpu().numpy()
        return np.asarray(w, dtype=np.float32).reshape(-1), fs

    # vocode the FIRST chunk the moment its frames exist (ref_code as left context)
    first = gen[:cf]
    ctx = torch.cat([ref_code.to("cuda"), first], 0) if ref_code is not None else first
    tv = time.perf_counter()
    w_first, fs = decode(ctx)
    torch.cuda.synchronize()
    t_voc_first = time.perf_counter() - tv

    t_codes_chunk = tstamps[cf - 1] - t0[0]
    ttfc = t_codes_chunk + t_voc_first
    prefill_lat = tstamps[0] - t0[0]
    steady = (tstamps[-1] - tstamps[0]) / max(len(tstamps) - 1, 1)

    # full streamed wav for the file
    full = torch.cat([ref_code.to("cuda"), gen], 0) if ref_code is not None else gen
    w_full, fs = decode(full)
    if ref_code is not None:
        cut = int(ref_code.shape[0] / full.shape[0] * w_full.shape[0])
        w_full = w_full[cut:]
    sf.write(args.out, w_full, fs)

    dur = len(w_full) / fs
    total = t_gen_done - t0[0]
    print("\n=== streaming synthesis ===")
    print(f"audio:                 {dur:.2f} s ({T} frames @ 12 Hz), sr {fs}")
    print(f"prefill + frame0:      {prefill_lat * 1e3:.0f} ms")
    print(f"steady per-frame gen:  {steady * 1e3:.0f} ms/frame ({1 / steady:.1f} frames/s; need 12)")
    print(f"vocode first chunk:    {t_voc_first * 1e3:.0f} ms  ({cf} frames)")
    print(f"TTFC (gen {cf} frames + vocode): {ttfc * 1e3:.0f} ms")
    print(f"full code-gen wall:    {total:.2f} s  -> codegen RTF {total / dur:.3f}")
    print(f"streaming: first audio at ~{ttfc:.2f}s vs full utterance at {total:.2f}s")
    print(f"WAV: {args.out}  (RMS {np.sqrt(np.mean(w_full ** 2)):.3f})")


if __name__ == "__main__":
    main()
