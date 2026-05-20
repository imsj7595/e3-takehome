"""megakernel_qwen_tts — fast Qwen3-TTS talker decode for Pipecat voice agents.

The public surface is intentionally tiny:

- `TalkerDecoder`  — generates audio tokens from text via the megakernel.
- `Codebook`       — converts audio tokens to a waveform.
- `InferenceServer`— streaming: text in → audio chunks out (composes the two above).
- `MegakernelTTSService` — Pipecat-compatible TTS service wrapping `InferenceServer`.
- `TalkerDims`, `load_talker_dims_from_model` — single source of truth for model dimensions.

Everything else is an implementation detail.
"""

from megakernel_qwen_tts.codebook import Codebook
from megakernel_qwen_tts.inference_server import InferenceServer
from megakernel_qwen_tts.pipecat_service import MegakernelTTSService
from megakernel_qwen_tts.qwen_tts_reference_service import Qwen3TTSReferenceService
from megakernel_qwen_tts.talker_config import TalkerDims, load_talker_dims_from_model
from megakernel_qwen_tts.talker_decoder import TalkerDecoder

__all__ = [
    "TalkerDecoder",
    "Codebook",
    "InferenceServer",
    "MegakernelTTSService",
    "Qwen3TTSReferenceService",
    "TalkerDims",
    "load_talker_dims_from_model",
]

__version__ = "0.1.0"
