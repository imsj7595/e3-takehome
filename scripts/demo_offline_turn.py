"""Offline end-to-end voice-agent turn: your voice in -> agent voice out.

    python scripts/demo_offline_turn.py --in-audio you.wav --out reply.wav

Pipeline (the same STT -> LLM -> TTS the live Pipecat demo uses, driven by a
file instead of a live mic):

    your recorded clip
        -> Deepgram STT (prerecorded REST)   ... transcript of what you said
        -> OpenAI LLM (gpt-4o-mini)          ... the agent's reply text
        -> Qwen3-TTS voice clone on the 5090 ... reply.wav you can hear

Why file-in/file-out instead of the live browser demo: this rented box has no
UDP egress for WebRTC media, so live mic streaming can't establish (see README
"Recording the demo"). This script exercises the full pipeline end-to-end with
your real voice and produces real 5090-synthesized audio; it just isn't
real-time. The megakernel talker is benchmarked separately
(scripts/benchmark.py, scripts/verify_correctness.py).

Env (see .env.example): DEEPGRAM_API_KEY, OPENAI_API_KEY.
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
import time

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("offline_turn")

SYSTEM_PROMPT = (
    "You are a concise, friendly voice agent helping a freight broker dispatcher. "
    "Keep replies under two sentences. Speak in plain English."
)

DEFAULT_REF_AUDIO = "https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen3-TTS-Repo/clone.wav"
DEFAULT_REF_TEXT = (
    "Okay. Yeah. I resent you. I love you. I respect you. But you know what? "
    "You blew it! And thanks to you."
)


def _require_env(name: str) -> str:
    v = os.environ.get(name)
    if not v:
        logger.error("Missing env var %s (see .env.example)", name)
        sys.exit(1)
    return v


def transcribe(path: str, api_key: str) -> str:
    """Deepgram prerecorded transcription via the stable REST endpoint."""
    import mimetypes
    import requests

    mime = mimetypes.guess_type(path)[0] or "audio/wav"
    with open(path, "rb") as f:
        audio = f.read()
    logger.info("STT: sending %d bytes (%s) to Deepgram...", len(audio), mime)
    t0 = time.perf_counter()
    resp = requests.post(
        "https://api.deepgram.com/v1/listen",
        params={"model": "nova-2", "smart_format": "true", "punctuate": "true"},
        headers={"Authorization": f"Token {api_key}", "Content-Type": mime},
        data=audio,
        timeout=60,
    )
    resp.raise_for_status()
    j = resp.json()
    transcript = j["results"]["channels"][0]["alternatives"][0]["transcript"].strip()
    logger.info("STT done in %.2fs -> %r", time.perf_counter() - t0, transcript)
    if not transcript:
        logger.warning("Empty transcript. Was the clip silent / too quiet?")
    return transcript


def llm_reply(user_text: str, api_key: str) -> str:
    from openai import OpenAI

    client = OpenAI(api_key=api_key)
    logger.info("LLM: asking gpt-4o-mini...")
    t0 = time.perf_counter()
    chat = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_text},
        ],
    )
    reply = chat.choices[0].message.content.strip()
    logger.info("LLM done in %.2fs -> %r", time.perf_counter() - t0, reply)
    return reply


def synthesize(text: str, model_path: str, out_path: str, ref_audio: str, ref_text: str,
               language: str) -> None:
    import numpy as np
    import soundfile as sf
    import torch
    from qwen_tts import Qwen3TTSModel

    torch.set_grad_enabled(False)
    logger.info("TTS: loading qwen-tts on the 5090...")
    t0 = time.perf_counter()
    model = Qwen3TTSModel.from_pretrained(model_path, dtype=torch.bfloat16, device_map="cuda")
    logger.info("TTS model loaded in %.1fs", time.perf_counter() - t0)

    t1 = time.perf_counter()
    wavs, sr = model.generate_voice_clone(
        text=text, language=language, ref_audio=ref_audio, ref_text=ref_text
    )
    torch.cuda.synchronize()
    synth_s = time.perf_counter() - t1

    audio = wavs[0] if isinstance(wavs, (list, tuple)) else wavs
    if isinstance(audio, torch.Tensor):
        audio = audio.detach().to(dtype=torch.float32, device="cpu").numpy()
    audio = np.asarray(audio, dtype=np.float32).flatten()
    dur = audio.size / float(sr)
    sf.write(out_path, audio, sr)
    logger.info(
        "TTS done: %.2fs synth for %.2fs audio (RTF %.2f) -> %s",
        synth_s, dur, synth_s / dur if dur else float("nan"), out_path,
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--in-audio", help="your recorded clip (wav/m4a/mp3); omit if using --say")
    p.add_argument("--out", default="/workspace/reply.wav")
    p.add_argument("--model", default=os.environ.get("QWEN3_TTS_PATH", "/workspace/models/qwen3-tts"))
    p.add_argument("--language", default="English")
    p.add_argument("--ref-audio", default=DEFAULT_REF_AUDIO)
    p.add_argument("--ref-text", default=DEFAULT_REF_TEXT)
    p.add_argument("--say", help="skip STT and use this text as the user turn (debug)")
    args = p.parse_args()

    if not args.say and not args.in_audio:
        logger.error("Provide --in-audio <clip> or --say <text>.")
        sys.exit(2)

    openai_key = _require_env("OPENAI_API_KEY")

    print("\n========== OFFLINE VOICE-AGENT TURN ==========", flush=True)
    if args.say:
        user_text = args.say
    else:
        deepgram_key = _require_env("DEEPGRAM_API_KEY")
        user_text = transcribe(args.in_audio, deepgram_key)
    if not user_text:
        logger.error("No user text to respond to. Aborting.")
        sys.exit(2)
    print(f'\n  YOU said:   "{user_text}"', flush=True)

    reply = llm_reply(user_text, openai_key)
    print(f'  AGENT says: "{reply}"\n', flush=True)

    synthesize(reply, args.model, args.out, args.ref_audio, args.ref_text, args.language)
    print(f"\n  -> agent audio written to {args.out}  (play it to hear the reply)", flush=True)
    print("==============================================\n", flush=True)


if __name__ == "__main__":
    main()
