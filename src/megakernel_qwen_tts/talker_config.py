"""Single source of truth for Qwen3-TTS talker dimensions and special tokens.

Three scripts (`run_demo.py`, `benchmark.py`, `verify_correctness.py`) previously
declared their own `MegakernelConfig` inline, which drifted from the analysis in
`docs/architecture_notes.md`. Centralizing here avoids that.

Values come from the Qwen3-TTS-12Hz-0.6B-Base `config.json` and the talker_config
block analyzed in `docs/architecture_notes.md`. If the model card changes, update
here and the three call sites stay correct.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass

from megakernel_qwen_tts.kernel_interface import MegakernelConfig

logger = logging.getLogger(__name__)


# Special audio-token IDs from talker_config (see architecture_notes.md §5).
# Used to build the prefill sequence and to detect end-of-utterance during decode.
CODEC_PAD_ID = 2148
CODEC_BOS_ID = 2149
CODEC_EOS_ID = 2150
CODEC_THINK_ID = 2154
CODEC_NOTHINK_ID = 2155
CODEC_THINK_BOS_ID = 2156
CODEC_THINK_EOS_ID = 2157

# Default language tag; English per the talker_config language_id map.
LANG_ID_ENGLISH = 2050


@dataclass(frozen=True)
class TalkerDims:
    """Talker decoder dimensions. Matches architecture_notes.md §2."""

    hidden_size: int = 1024
    num_layers: int = 28
    num_attention_heads: int = 16
    num_kv_heads: int = 8
    head_dim: int = 128
    intermediate_size: int = 3072
    vocab_size: int = 3072          # audio-token vocab, NOT text vocab
    max_seq_len: int = 32768
    rope_theta: float = 1_000_000.0

    # Text-side projection (outside the kernel hot path — see notes §6).
    text_hidden_size: int = 2048
    text_vocab_size: int = 151_936

    def to_kernel_config(self) -> MegakernelConfig:
        return MegakernelConfig(
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            num_attention_heads=self.num_attention_heads,
            num_kv_heads=self.num_kv_heads,
            head_dim=self.head_dim,
            intermediate_size=self.intermediate_size,
            vocab_size=self.vocab_size,
            max_seq_len=self.max_seq_len,
            rope_theta=self.rope_theta,
        )


def load_talker_dims_from_model(model_path: str) -> TalkerDims:
    """Read `<model_path>/config.json` and pull the talker block.

    Falls back to the hard-coded defaults (which match the published 0.6B base
    talker) if the file is missing — useful for local dev without weights.
    """
    cfg_path = os.path.join(model_path, "config.json")
    if not os.path.isfile(cfg_path):
        logger.warning("No config.json at %s; using defaults from architecture_notes.md", cfg_path)
        return TalkerDims()

    with open(cfg_path) as f:
        raw = json.load(f)

    # The talker block lives at `talker_config` on Qwen3-TTS; tolerate both shapes
    # in case a checkpoint flattens it.
    talker = raw.get("talker_config", raw)

    return TalkerDims(
        hidden_size=talker.get("hidden_size", 1024),
        num_layers=talker.get("num_hidden_layers", 28),
        num_attention_heads=talker.get("num_attention_heads", 16),
        num_kv_heads=talker.get("num_key_value_heads", 8),
        head_dim=talker.get("head_dim", 128),
        intermediate_size=talker.get("intermediate_size", 3072),
        vocab_size=talker.get("vocab_size", 3072),
        max_seq_len=talker.get("max_position_embeddings", 32768),
        rope_theta=talker.get("rope_theta", 1_000_000.0),
        text_hidden_size=raw.get("text_config", {}).get("hidden_size", 2048),
        text_vocab_size=raw.get("text_config", {}).get("vocab_size", 151_936),
    )
