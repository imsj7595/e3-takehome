"""Pipecat-compatible TTS service backed by the `qwen-tts` HF reference.

This is the demo's active TTS path while the megakernel multi-step KV cache
bug is open (see `docs/architecture_notes.md` §11). The same `KernelBackend`
abstraction in `kernel_interface.py` lets us swap to the megakernel later
without changing this file or the Pipecat pipeline.

Generates per-utterance audio (not per-token streaming) — `qwen-tts` does not
expose a token-level streaming API. Pipecat still gets the audio chunked at
the Pipecat frame size for downstream playback, so the user experience is
"first audio out as soon as the model finishes synthesis" rather than
"first audio out at first-token". TTFC will reflect this — we report it
honestly in the README's perf section.

The downloaded checkpoint is `Qwen3-TTS-12Hz-0.6B-Base`, whose only
supported generate entrypoint is `generate_voice_clone(text, language,
ref_audio, ref_text)`. The defaults below use the reference clip bundled
in the model's HF README so the demo works out-of-the-box; users can pass
their own 3-10s clip + transcript at construction time.
"""
from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import AsyncGenerator

import numpy as np

logger = logging.getLogger(__name__)

try:
    from pipecat.frames.frames import Frame, TTSAudioRawFrame
    from pipecat.services.tts_service import TTSService
    _PIPECAT_AVAILABLE = True
except ImportError:  # pragma: no cover
    logger.warning("pipecat-ai not installed; Qwen3TTSReferenceService will be a stub.")
    _PIPECAT_AVAILABLE = False

    class TTSService:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs) -> None: ...

    class Frame: ...
    class TTSAudioRawFrame(Frame):
        def __init__(self, audio: bytes, sample_rate: int, num_channels: int, **kwargs) -> None: ...


# Frame size for downstream Pipecat consumers. 20ms at 24kHz = 480 samples.
DEFAULT_FRAME_SAMPLES = 480
DEFAULT_SAMPLE_RATE = 24000

# Bundled-in-the-HF-README reference clip. Hosted by Alibaba so it's the same
# clip everyone gets from the official quickstart.
DEFAULT_REF_AUDIO = (
    "https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen3-TTS-Repo/clone.wav"
)
DEFAULT_REF_TEXT = (
    "Okay. Yeah. I resent you. I love you. I respect you. But you know what? "
    "You blew it! And thanks to you."
)


class Qwen3TTSReferenceService(TTSService):
    """TTS service that synthesizes audio with `qwen-tts` and streams it to Pipecat
    one ~20ms PCM frame at a time.

    Loads the model once on construction (~5s on RTX 5090, ~2GB VRAM). Subsequent
    `run_tts(text)` calls just run `generate_voice_clone` and chunk the result.
    """

    def __init__(
        self,
        model_path: str,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        frame_samples: int = DEFAULT_FRAME_SAMPLES,
        ref_audio: str = DEFAULT_REF_AUDIO,
        ref_text: str = DEFAULT_REF_TEXT,
        language: str = "English",
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self._sample_rate = sample_rate
        self._frame_samples = frame_samples
        self._ref_audio = ref_audio
        self._ref_text = ref_text
        self._language = language
        self._model = self._load_model(model_path)

    @staticmethod
    def _load_model(model_path: str):
        try:
            import torch
            from qwen_tts import Qwen3TTSModel
        except ImportError as e:
            raise RuntimeError(
                "qwen-tts not installed. Run `pip install qwen-tts` on the GPU box."
            ) from e

        logger.info("Loading qwen-tts reference model from %s ...", model_path)
        t0 = time.perf_counter()
        m = Qwen3TTSModel.from_pretrained(
            model_path,
            dtype=torch.bfloat16,
            device_map="cuda",
        )
        logger.info("qwen-tts loaded in %.1fs", time.perf_counter() - t0)
        return m

    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame, None]:
        """Pipecat (>=1.x) calls this per user-turn response. Yields audio frames.

        Pipecat's `TTSService` base class emits `TTSStartedFrame`/`TTSStoppedFrame`
        and TTFB metrics around this call, so we yield only `TTSAudioRawFrame`s.
        Each frame must carry `context_id` so the base class routes it to the
        right audio context (1.x added per-turn audio contexts).
        """
        if not text.strip():
            return

        logger.debug("TTS synthesize: %r", text[:80])
        try:
            audio = await self._synthesize(text)
            # `audio` is float32 PCM in [-1, 1] at self._sample_rate.
            # Chunk into Pipecat frames so downstream gets a stream.
            n = audio.shape[0]
            for start in range(0, n, self._frame_samples):
                chunk = audio[start : start + self._frame_samples]
                yield TTSAudioRawFrame(
                    audio=_pcm_float_to_int16_bytes(chunk),
                    sample_rate=self._sample_rate,
                    num_channels=1,
                    context_id=context_id,
                )
                # Yield to event loop so the transport can push the frame.
                await asyncio.sleep(0)
        except Exception:
            logger.exception("TTS synthesis failed for text=%r", text[:80])
            raise

    async def _synthesize(self, text: str) -> np.ndarray:
        """Run `qwen-tts` voice-clone to produce a float32 PCM array at
        `self._sample_rate`.

        Runs the model.generate call in a thread to keep the event loop
        responsive (the model call is synchronous and ~1-2s on a 5090).
        """
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, self._generate_sync, text)

    def _generate_sync(self, text: str) -> np.ndarray:
        import torch

        # 0.6B-Base only supports voice cloning. See the HF model card:
        # https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-Base
        wavs, sr = self._model.generate_voice_clone(
            text=text,
            language=self._language,
            ref_audio=self._ref_audio,
            ref_text=self._ref_text,
        )

        # `wavs` is typically a list/tuple of audio tensors (one per batch
        # item). We requested batch=1, so wavs[0] is our clip.
        audio = wavs[0] if isinstance(wavs, (list, tuple)) else wavs

        if isinstance(audio, torch.Tensor):
            audio = audio.detach().to(dtype=torch.float32, device="cpu").numpy()
        audio = np.asarray(audio, dtype=np.float32).flatten()

        # If the model returns audio at a different rate than the Pipecat
        # transport expects, resample. The 12Hz tokenizer typically decodes
        # to 24kHz, which matches our default.
        if sr != self._sample_rate:
            audio = _linear_resample(audio, sr, self._sample_rate)

        return audio


def _pcm_float_to_int16_bytes(pcm: np.ndarray) -> bytes:
    """float32 PCM in [-1, 1] → int16 little-endian bytes (Pipecat wire format)."""
    clipped = np.clip(pcm, -1.0, 1.0)
    return (clipped * 32767.0).astype(np.int16).tobytes()


def _linear_resample(audio: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    """Tiny linear resampler. Quality is fine for speech given the typical
    24kHz↔24kHz no-op, and avoids pulling in scipy/torchaudio just for this.
    """
    if src_rate == dst_rate or audio.size == 0:
        return audio
    duration = audio.size / float(src_rate)
    n_dst = int(round(duration * dst_rate))
    if n_dst <= 0:
        return audio.astype(np.float32)
    x_src = np.linspace(0.0, duration, num=audio.size, endpoint=False, dtype=np.float64)
    x_dst = np.linspace(0.0, duration, num=n_dst, endpoint=False, dtype=np.float64)
    return np.interp(x_dst, x_src, audio).astype(np.float32)
