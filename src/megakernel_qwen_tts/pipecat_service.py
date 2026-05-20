"""Pipecat-compatible TTS service wrapping `InferenceServer`.

Pipecat expects TTS services to subclass `TTSService` and yield `TTSAudioRawFrame`
instances via an async generator from `run_tts()`. We honor that contract and do
nothing else.

If `pipecat-ai` isn't installed (e.g. linting on a machine without it), the import
guard falls back to a stub so the rest of the package stays importable.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncGenerator

import numpy as np

from megakernel_qwen_tts.inference_server import InferenceConfig, InferenceServer

logger = logging.getLogger(__name__)

try:
    from pipecat.frames.frames import Frame, TTSAudioRawFrame, TTSStartedFrame, TTSStoppedFrame
    from pipecat.services.tts_service import TTSService
    _PIPECAT_AVAILABLE = True
except ImportError:  # pragma: no cover
    logger.warning("pipecat-ai not installed; MegakernelTTSService will be a stub.")
    _PIPECAT_AVAILABLE = False

    class TTSService:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs) -> None: ...

    class Frame:  # type: ignore[no-redef]
        ...

    class TTSAudioRawFrame(Frame):  # type: ignore[no-redef]
        def __init__(self, audio: bytes, sample_rate: int, num_channels: int) -> None: ...

    class TTSStartedFrame(Frame): ...  # type: ignore[no-redef]
    class TTSStoppedFrame(Frame): ...  # type: ignore[no-redef]


class MegakernelTTSService(TTSService):
    """TTS service that streams Qwen3-TTS audio via the megakernel."""

    def __init__(self, config: InferenceConfig, **kwargs) -> None:
        super().__init__(**kwargs)
        self._inference = InferenceServer(config)
        self._sample_rate = config.codebook.sample_rate

    async def run_tts(self, text: str) -> AsyncGenerator[Frame, None]:
        """Generate streaming audio frames for `text`.

        Pipecat will iterate this generator and push frames downstream the moment
        each one arrives. Do not buffer.
        """
        if not text:
            return

        logger.debug("run_tts: %r", text)
        yield TTSStartedFrame()

        try:
            async for pcm, metrics in self._inference.synthesize(text):
                frame = TTSAudioRawFrame(
                    audio=_pcm_float_to_int16_bytes(pcm),
                    sample_rate=self._sample_rate,
                    num_channels=1,
                )
                yield frame
        except Exception:
            logger.exception("TTS synthesis failed")
            raise
        finally:
            yield TTSStoppedFrame()


def _pcm_float_to_int16_bytes(pcm: np.ndarray) -> bytes:
    """Convert float32 PCM in [-1, 1] to int16 little-endian bytes (Pipecat's wire format)."""
    clipped = np.clip(pcm, -1.0, 1.0)
    return (clipped * 32767.0).astype(np.int16).tobytes()
