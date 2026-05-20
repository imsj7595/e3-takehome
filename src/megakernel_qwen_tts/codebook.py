"""Qwen3-TTS codebook generator: audio tokens → audio waveform.

Stage 2 of Qwen3-TTS. **We do NOT optimize this.** By design, the
megakernel replaces the talker decoder only. The codebook is used as-is from the
Hugging Face reference implementation.

This module's job is just to wrap the HF code in a streaming-friendly interface so
it can consume the talker's audio-token stream and emit PCM frames as they're ready.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from dataclasses import dataclass

import numpy as np

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CodebookConfig:
    model_path: str
    sample_rate: int = 24000        # TODO(gpu-box): confirm from Qwen3-TTS model card
    chunk_size_tokens: int = 25     # how many audio tokens to decode per emit
    # ^ small chunk = lower TTFC, more overhead. Tune on the 5090.


class Codebook:
    """Streams PCM frames from a stream of audio tokens."""

    def __init__(self, config: CodebookConfig) -> None:
        self.config = config
        self._model = self._load_model()

    def _load_model(self):
        # TODO(gpu-box): load the Qwen3-TTS codebook component from the HF repo.
        # The exact module name depends on the model release — read the model card.
        return None

    async def stream(
        self, audio_tokens: AsyncIterator[int]
    ) -> AsyncIterator[np.ndarray]:
        """Consume audio tokens, emit float32 PCM frames at `sample_rate`.

        Yields chunks every `chunk_size_tokens` to keep latency low. The first
        yield is the dominant contributor to TTFC.
        """
        buf: list[int] = []
        async for tok in audio_tokens:
            buf.append(tok)
            if len(buf) >= self.config.chunk_size_tokens:
                pcm = self._decode_chunk(buf)
                buf.clear()
                yield pcm
        # Tail.
        if buf:
            yield self._decode_chunk(buf)

    def _decode_chunk(self, audio_tokens: list[int]) -> np.ndarray:
        """Run the codebook on a chunk of audio tokens → PCM.

        TODO(gpu-box): call the real Qwen3-TTS codebook here. Should return float32
        in [-1, 1] at self.config.sample_rate.
        """
        # Placeholder for dev: emits silence of approximately the right duration.
        # This keeps the Pipecat pipeline runnable end-to-end without the model
        # loaded. Replace before benchmarking.
        samples_per_token = int(self.config.sample_rate * 0.020)  # ~20ms per token
        return np.zeros(len(audio_tokens) * samples_per_token, dtype=np.float32)
