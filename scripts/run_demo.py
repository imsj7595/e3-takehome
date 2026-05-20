"""End-to-end Pipecat voice agent demo.

Pipeline:
    Mic → Deepgram STT → OpenAI LLM → Qwen3-TTS (HF reference) → Speakers

Runs on the RTX 5090 box (qwen-tts and Pipecat audio I/O live there).

Required env vars (see .env.example):
    DEEPGRAM_API_KEY    Sign up at deepgram.com (free $200 credit).
    OPENAI_API_KEY      platform.openai.com → API Keys.
    HF_TOKEN            For downloading Qwen3-TTS weights.
    QWEN3_TTS_PATH      Local path to Qwen3-TTS weights (defaults to
                        /workspace/models/qwen3-tts).

Run:
    python scripts/run_demo.py
"""
from __future__ import annotations

import asyncio
import logging
import os
import sys

# Make `src/` importable.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), os.pardir, "src"))

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("demo")


SYSTEM_PROMPT = (
    "You are a concise, friendly voice agent helping a freight broker dispatcher. "
    "Keep replies under two sentences. Speak in plain English."
)


def _require_env(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        logger.error("Missing required env var: %s. See .env.example.", name)
        sys.exit(1)
    return value


async def main() -> None:
    # Import inside main so missing optional deps fail with a clear message
    # rather than at module load.
    try:
        from pipecat.frames.frames import EndFrame
        from pipecat.pipeline.pipeline import Pipeline
        from pipecat.pipeline.runner import PipelineRunner
        from pipecat.pipeline.task import PipelineTask
        from pipecat.processors.aggregators.llm_context import LLMContext
        from pipecat.processors.aggregators.llm_response_universal import (
            LLMContextAggregatorPair,
        )
        from pipecat.services.deepgram.stt import DeepgramSTTService
        from pipecat.services.openai.llm import OpenAILLMService
        from pipecat.transports.local.audio import (
            LocalAudioTransport,
            LocalAudioTransportParams,
        )
    except ImportError as e:
        logger.error("Pipecat not installed (or missing extras): %s", e)
        logger.error("On the GPU box: pip install 'pipecat-ai[deepgram,openai,local]'")
        return

    from megakernel_qwen_tts.qwen_tts_reference_service import Qwen3TTSReferenceService

    deepgram_key = _require_env("DEEPGRAM_API_KEY")
    openai_key = _require_env("OPENAI_API_KEY")
    model_path = os.environ.get("QWEN3_TTS_PATH", "/workspace/models/qwen3-tts")

    transport = LocalAudioTransport(
        LocalAudioTransportParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            audio_out_sample_rate=24000,
        )
    )

    stt = DeepgramSTTService(api_key=deepgram_key)
    llm = OpenAILLMService(
        api_key=openai_key,
        settings=OpenAILLMService.Settings(model="gpt-4o-mini"),
    )
    tts = Qwen3TTSReferenceService(model_path=model_path)

    # The LLM context aggregator turns transcripts into chat turns and
    # accumulates the model's responses. Pipecat 1.x replaced the old
    # OpenAILLMContext + llm.create_context_aggregator() with the
    # provider-neutral LLMContext + LLMContextAggregatorPair.
    context = LLMContext(messages=[{"role": "system", "content": SYSTEM_PROMPT}])
    context_aggregator = LLMContextAggregatorPair(context)

    pipeline = Pipeline(
        [
            transport.input(),
            stt,
            context_aggregator.user(),
            llm,
            tts,
            transport.output(),
            context_aggregator.assistant(),
        ]
    )

    task = PipelineTask(pipeline)
    runner = PipelineRunner()

    logger.info("Voice agent up. Talk into your mic. Ctrl-C to quit.")
    try:
        await runner.run(task)
    except KeyboardInterrupt:
        await task.queue_frame(EndFrame())
        logger.info("Bye.")


if __name__ == "__main__":
    asyncio.run(main())
