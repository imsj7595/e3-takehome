"""End-to-end streaming inference: text in → PCM frames out.

Composes `TalkerDecoder` (text → audio tokens) and `Codebook` (audio tokens → PCM)
into a single async generator. This is what `pipecat_service.py` wraps.

Streaming correctness rule: every chunk yielded here must be emitted as soon as it's
ready. Do not collect, do not pre-buffer.
"""

from __future__ import annotations

import logging
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass

import numpy as np

from megakernel_qwen_tts.codebook import Codebook, CodebookConfig
from megakernel_qwen_tts.talker_decoder import TalkerConfig, TalkerDecoder

logger = logging.getLogger(__name__)


@dataclass
class StreamMetrics:
    """Per-utterance timing. Captured in real time during streaming."""

    started_at: float = 0.0
    first_chunk_at: float = 0.0
    last_chunk_at: float = 0.0
    n_chunks: int = 0
    n_samples: int = 0

    @property
    def ttfc_ms(self) -> float:
        return (self.first_chunk_at - self.started_at) * 1000.0 if self.first_chunk_at else float("nan")

    @property
    def total_audio_seconds(self) -> float:
        return self.n_samples / 24000.0  # TODO: pull sample_rate from config

    @property
    def wall_seconds(self) -> float:
        return self.last_chunk_at - self.started_at if self.last_chunk_at else 0.0

    @property
    def rtf(self) -> float:
        audio_s = self.total_audio_seconds
        return self.wall_seconds / audio_s if audio_s > 0 else float("nan")


@dataclass(frozen=True)
class InferenceConfig:
    talker: TalkerConfig
    codebook: CodebookConfig


class InferenceServer:
    """Streaming TTS server: text → PCM, audio-chunk-by-audio-chunk."""

    def __init__(self, config: InferenceConfig) -> None:
        self.config = config
        self.talker = TalkerDecoder(config.talker)
        self.codebook = Codebook(config.codebook)

    async def synthesize(self, text: str) -> AsyncIterator[tuple[np.ndarray, StreamMetrics]]:
        """Synthesize speech for `text`, yielding (pcm_chunk, running_metrics).

        Yields a tuple so the caller (e.g. Pipecat service, benchmark) can capture
        timing without re-instrumenting the pipeline.
        """
        metrics = StreamMetrics(started_at=time.perf_counter())

        audio_token_stream = self.talker.stream(text)
        async for pcm in self.codebook.stream(audio_token_stream):
            now = time.perf_counter()
            if metrics.n_chunks == 0:
                metrics.first_chunk_at = now
                logger.debug("TTFC: %.1f ms", metrics.ttfc_ms)
            metrics.last_chunk_at = now
            metrics.n_chunks += 1
            metrics.n_samples += pcm.shape[0]
            yield pcm, metrics
