"""Unit tests for the streaming glue (no CUDA, no model weights).

Mocks the kernel backend so we can exercise the streaming code path on any
machine. Real numerical correctness lives in `scripts/verify_correctness.py`.
"""

from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pytest

from megakernel_qwen_tts.codebook import CodebookConfig
from megakernel_qwen_tts.inference_server import InferenceConfig, InferenceServer
from megakernel_qwen_tts.kernel_interface import MegakernelConfig
from megakernel_qwen_tts.talker_decoder import TalkerConfig, TalkerDecoder


class FakeBackend:
    """Emits a fixed sequence of tokens then EOS.

    The talker decoder calls `step()` once per prefill token AND once per decode
    token. The test only cares about decode output, so we discard the first
    `n_prefill_steps` calls and start emitting `seq` after that. The default
    matches the placeholder tokenizer (3 text tokens) + 3 control tokens.
    """

    def __init__(self, seq: list[int] | None = None, n_prefill_steps: int = 6) -> None:
        self.seq = seq or [10, 11, 12, 13, 14, 0]  # trailing 0 = EOS in the test config
        self.n_prefill_steps = n_prefill_steps
        self.calls = 0
        self.i = 0

    def step(self, _input_ids: np.ndarray) -> int:
        self.calls += 1
        if self.calls <= self.n_prefill_steps:
            return -1  # never matches eos_token_id (set to 0 below)
        if self.i >= len(self.seq):
            return 0
        v = self.seq[self.i]
        self.i += 1
        return v

    def reset(self) -> None:
        self.calls = 0
        self.i = 0


def _make_config() -> InferenceConfig:
    return InferenceConfig(
        talker=TalkerConfig(
            model_path="/tmp/no-such-path",
            kernel_config=MegakernelConfig(
                hidden_size=1024, num_layers=2, num_attention_heads=4,
                num_kv_heads=2, head_dim=64, intermediate_size=2048,
                vocab_size=8192, max_seq_len=128,
            ),
            backend="megakernel",
            max_audio_tokens=64,
            eos_token_id=0,
        ),
        codebook=CodebookConfig(model_path="/tmp/no-such-path", chunk_size_tokens=2),
    )


@pytest.mark.asyncio
async def test_streaming_yields_chunks_incrementally() -> None:
    """The server must yield more than one chunk for a multi-token output."""
    cfg = _make_config()

    with patch("megakernel_qwen_tts.talker_decoder.get_backend", return_value=FakeBackend()):
        server = InferenceServer(cfg)
        chunks: list[np.ndarray] = []
        async for pcm, _m in server.synthesize("hello"):
            chunks.append(pcm)

    assert len(chunks) >= 2, "must stream; got 1 buffered chunk"
    assert all(c.dtype == np.float32 for c in chunks)


@pytest.mark.asyncio
async def test_eos_stops_decode() -> None:
    """Hitting EOS terminates the stream cleanly."""
    cfg = _make_config()
    fake = FakeBackend(seq=[7, 0, 99, 99])  # EOS at index 1

    with patch("megakernel_qwen_tts.talker_decoder.get_backend", return_value=fake):
        talker = TalkerDecoder(cfg.talker)
        out: list[int] = []
        async for t in talker.stream("x"):
            out.append(t)

    assert out == [7]
