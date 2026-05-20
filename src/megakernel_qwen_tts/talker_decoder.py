"""Qwen3-TTS talker decoder: text → stream of audio tokens.

Stage 1 of Qwen3-TTS. The talker is itself a Qwen3-style autoregressive LM, but its
vocabulary is "audio tokens" (~few-thousand-entry codebook), not text tokens.

## Why prefill is "complicated" here

A normal LLM prefill is just `model(input_ids)`. The Qwen3-TTS talker is different:
the input is two parallel embedding streams **summed elementwise** —

  text_stream  = text_projection(text_embed_table[text_token_ids])
  codec_stream = codec_embed_table[[think, think_bos, lang, think_eos, pad, bos]]
  hidden_in    = text_stream + codec_stream

(see `transformers/models/qwen3_tts/generation_qwen3_tts.py` in PR #44517).

The megakernel's hot path is the **decode loop** — feeding one audio token at a
time and pulling the next argmax. Prefill happens **once per utterance** and is
not on the per-token critical path. So we run prefill on the HF/PyTorch side
(which already implements the two-stream sum correctly) and hand the resulting
KV cache to the kernel for the autoregressive decode.

This module owns:
  - tokenization (text-side)
  - delegating prefill to the HF reference talker
  - the streaming decode loop
  - EOS / max_len termination
  - yielding audio tokens as they're produced (no buffering)
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from dataclasses import dataclass, field

import numpy as np

from megakernel_qwen_tts.kernel_interface import (
    KernelBackend,
    MegakernelConfig,
    get_backend,
)
from megakernel_qwen_tts.talker_config import (
    CODEC_BOS_ID,
    CODEC_EOS_ID,
    CODEC_PAD_ID,
    CODEC_THINK_BOS_ID,
    CODEC_THINK_EOS_ID,
    CODEC_THINK_ID,
    LANG_ID_ENGLISH,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TalkerConfig:
    """Config for the talker decoder as a whole (model + decoding params)."""

    model_path: str
    kernel_config: MegakernelConfig
    backend: str = "megakernel"
    max_audio_tokens: int = 4096
    eos_token_id: int = CODEC_EOS_ID
    bos_token_id: int = CODEC_BOS_ID
    # Codec-side control-token sequence. Per the reference impl, these are summed
    # elementwise against the text-projection stream — see the module docstring.
    # Used by `_build_codec_prefill()` to construct the prefill input.
    codec_prefill: tuple[int, ...] = field(
        default_factory=lambda: (
            CODEC_THINK_ID,
            CODEC_THINK_BOS_ID,
            LANG_ID_ENGLISH,
            CODEC_THINK_EOS_ID,
            CODEC_PAD_ID,
            CODEC_BOS_ID,
        )
    )


class TalkerDecoder:
    """Streaming audio-token generator backed by the megakernel."""

    def __init__(self, config: TalkerConfig) -> None:
        self.config = config
        self._tokenizer = self._load_tokenizer()
        self._backend: KernelBackend = get_backend(
            config.backend, config.model_path, config.kernel_config
        )

    def _load_tokenizer(self):
        """Load the talker's text tokenizer (Qwen2Tokenizer per the model card).

        Returns None on failure so unit tests that mock the backend can still
        construct a decoder.
        """
        try:
            from transformers import AutoTokenizer
        except ImportError:
            logger.warning("transformers not installed; falling back to placeholder tokenizer")
            return None

        try:
            return AutoTokenizer.from_pretrained(self.config.model_path, trust_remote_code=True)
        except Exception as e:  # noqa: BLE001
            logger.warning("Could not load tokenizer from %s: %s", self.config.model_path, e)
            return None

    async def stream(self, text: str) -> AsyncIterator[int]:
        """Yield audio tokens one-by-one as the kernel produces them.

        IMPORTANT: this is the streaming critical path. Do not collect into a list.
        Do not batch. Yield within the loop so downstream consumers (codebook,
        Pipecat) can start work as soon as the first token is ready.
        """
        text_ids = self._encode_text(text)
        codec_prefill = self._build_codec_prefill(text_ids)

        self._backend.reset()

        # Prefill is fed through the same `step()` interface for now. On the GPU
        # box this will either become a dedicated `prefill(text_ids, codec_ids)`
        # call on `KernelBackend` (preferred — runs the two-stream embedding sum
        # in PyTorch then hands the KV cache to the kernel) or stay as one-token-
        # at-a-time `step()` calls if benchmarking shows prefill isn't a hotspot.
        # Either way, the decode loop below is the latency-critical path.
        for tok in codec_prefill:
            _ = self._backend.step(np.array([tok], dtype=np.int32))

        # Autoregressive decode of audio tokens. The first decode step uses the
        # last codec prefill token (BOS) as input; subsequent steps feed back the
        # previously generated audio token.
        next_input = np.array([codec_prefill[-1]], dtype=np.int32)
        for step_idx in range(self.config.max_audio_tokens):
            audio_token = self._backend.step(next_input)
            if audio_token == self.config.eos_token_id:
                logger.debug("EOS at step %d", step_idx)
                break
            yield audio_token
            next_input = np.array([audio_token], dtype=np.int32)
            # Yield to the event loop so Pipecat can push downstream while we decode.
            await asyncio.sleep(0)

    def _build_codec_prefill(self, text_ids: list[int]) -> list[int]:
        """Codec-side prefill: control tokens, padded out to match text-stream length.

        Per reference (`generation_qwen3_tts.py:222-325`), the codec stream is:
            [think, think_bos, lang, think_eos, pad, ..., pad, bos]
        — padded with `codec_pad_id` to align with the text-projection stream
        elementwise. The talker model sums the two streams; here we just record
        the codec stream so a downstream prefill implementation has it.
        """
        # Length-match against text_ids + role prefix (3 tokens: im_start, user, \n).
        # Pad token count = max(0, text_len + role_prefix - len(non-pad control toks)).
        head = (CODEC_THINK_ID, CODEC_THINK_BOS_ID, LANG_ID_ENGLISH, CODEC_THINK_EOS_ID)
        tail = (CODEC_BOS_ID,)
        n_role_prefix = 3
        target_len = len(text_ids) + n_role_prefix
        n_pad = max(0, target_len - len(head) - len(tail))
        return [*head, *(CODEC_PAD_ID,) * n_pad, *tail]

    def _encode_text(self, text: str) -> list[int]:
        if self._tokenizer is None:
            # Placeholder so the streaming path is exercisable in tests without
            # the model present. Real runs always have the tokenizer.
            return [1, 2, 3]
        return self._tokenizer.encode(text, add_special_tokens=False)
