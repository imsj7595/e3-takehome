#!/usr/bin/env bash
# One-shot setup for the RTX 5090 box (Vast.ai or equivalent).
# Run this once after SSHing into a fresh GPU instance with the NVIDIA CUDA template.
#
# Prerequisites:
#   - CUDA 12.8+ with nvcc on PATH
#   - Python 3.11 or 3.12
#   - HF_TOKEN env var set (or run `hf auth login` first)
#
# Usage:
#   export HF_TOKEN=hf_xxxxxxxxxxxxxxxxxxxx
#   bash scripts/setup_gpu_box.sh

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORKDIR="${WORKDIR:-/workspace}"
MODELS_DIR="${WORKDIR}/models/qwen3-tts"

echo "==> Sanity check: GPU + CUDA"
nvidia-smi | grep -E "RTX 5090|CUDA" || { echo "no RTX 5090 visible"; exit 1; }
nvcc --version | grep -E "release"

# Some CUDA base images ship only `python3`, not `python`. The qwen_megakernel
# build.py and our scripts call bare `python`, so make sure it resolves.
if ! command -v python >/dev/null 2>&1; then
    echo "==> 'python' not found; symlinking to python3"
    ln -sf "$(command -v python3)" /usr/local/bin/python
fi

# Verified 2026-05-20 on RTX 5090 / CUDA 13.1 (sm_120). torchaudio (needed by
# qwen-tts) has no cu130 build past 2.11, so pin the whole stack to torch 2.11 +
# torchaudio 2.11 (cu130). The megakernel decode also benches identically on
# torch 2.12.0+cu130, but the codec path needs torchaudio, hence 2.11.
echo "==> Installing PyTorch 2.11 + torchaudio (cu130)"
pip install --quiet "torch==2.11.0" "torchaudio==2.11.0" --index-url https://download.pytorch.org/whl/cu130
python -c "import torch; assert torch.cuda.is_available(), 'no CUDA'; print('torch:', torch.__version__)"

echo "==> Installing core deps (safetensors, numpy, pydantic) + HF hub CLI"
pip install --quiet "numpy<2.3" safetensors pydantic "huggingface_hub[cli]"

# qwen-tts pins transformers==4.57.3 (the version that ships the Qwen3-TTS codec).
# We pin torch/torchaudio so qwen-tts's deps can't pull a mismatched torch.
echo "==> Installing qwen-tts (official Qwen3-TTS package) + transformers 4.57.3"
printf 'torch==2.11.0+cu130\ntorchaudio==2.11.0+cu130\n' > /tmp/_constraints.txt
pip install --quiet -c /tmp/_constraints.txt qwen-tts
# NOTE: transformers 5.x dropped the bundled `qwen3_tts` model type; the talker
# *reference* in verify_correctness.py is built from transformers.Qwen3Model
# loaded with the talker weights (the backbone is standard Qwen3). qwen-tts brings
# the full codec stack for real-audio synthesis (scripts/synthesize_wav.py).

echo "==> Cloning AlpinDale's megakernel"
if [ ! -d "${WORKDIR}/qwen_megakernel" ]; then
    git clone https://github.com/AlpinDale/qwen_megakernel.git "${WORKDIR}/qwen_megakernel"
fi
cd "${WORKDIR}/qwen_megakernel"
pip install --quiet -r requirements.txt

echo "==> Applying our patches to the megakernel"
# git apply the captured patches (kernel.cu = LDG_VOCAB_SIZE override + the LM-head
# reduction fix; build.py = expose -DLDG_VOCAB_SIZE). Idempotent: skip if already
# applied. These supersede the old sed one-liner, which only did LDG_VOCAB_SIZE and
# would MISS the LM-head fix (the cause of the "multi-step divergence", §11).
if git apply --reverse --check "${REPO_ROOT}/megakernel_patches/kernel.cu.patch" 2>/dev/null; then
    echo "    - patches already applied (skip)"
else
    git apply "${REPO_ROOT}/megakernel_patches/kernel.cu.patch" \
              "${REPO_ROOT}/megakernel_patches/build.py.patch"
    echo "    - kernel.cu + build.py patched"
fi

echo "==> Copying our Qwen3-TTS loader into the megakernel package"
cp "${REPO_ROOT}/megakernel_patches/model_tts.py" qwen_megakernel/model_tts.py

echo "==> Downloading Qwen3-TTS weights (~2.5 GB)"
mkdir -p "${MODELS_DIR}"
if [ ! -f "${MODELS_DIR}/config.json" ]; then
    huggingface-cli download Qwen/Qwen3-TTS-12Hz-0.6B-Base --local-dir "${MODELS_DIR}"
else
    echo "    - already downloaded (skip)"
fi

# Force a clean rebuild so the kernel picks up the patched csrc/kernel.cu.
echo "==> Clearing torch extension cache (force rebuild with patches)"
rm -rf ~/.cache/torch_extensions /tmp/torch_extensions

echo "==> Installing Pipecat (STT/LLM/TTS pipeline for the demos)"
# [local] = LocalAudioTransport for the on-box mic demo (scripts/run_demo.py);
# deepgram/openai = the STT + LLM services, also used by demo_offline_turn.py.
# Constrained so pipecat's deps can't pull a mismatched torch.
pip install --quiet -c /tmp/_constraints.txt \
    "pipecat-ai[deepgram,openai,local]>=0.0.30" requests

echo "==> Install this package (editable) so the scripts/tests can import it"
cd "${REPO_ROOT}"
pip install --quiet -e . --no-deps

echo
echo "==> Numerical correctness: megakernel talker vs HF reference (builds the"
echo "    kernel on first run; teacher-forced argmax match, see §11)"
QWEN3_TTS_PATH="${MODELS_DIR}" MEGAKERNEL_PATH="${WORKDIR}/qwen_megakernel" \
    python "${REPO_ROOT}/scripts/verify_correctness.py"

echo
echo "==> Decode throughput benchmark (megakernel vs HF reference)"
QWEN3_TTS_PATH="${MODELS_DIR}" MEGAKERNEL_PATH="${WORKDIR}/qwen_megakernel" \
    python "${REPO_ROOT}/scripts/benchmark.py" --backend megakernel --steps 200 --runs 5

echo
echo "==> (optional) Synthesize a WAV you can listen to (no mic needed):"
echo "    python ${REPO_ROOT}/scripts/synthesize_wav.py --out /workspace/out.wav"
echo
echo "==> Done. Megakernel adapted + verified for the Qwen3-TTS talker."
echo
echo "    Voice agent demo — two ways (see README 'Running the voice demo' +"
echo "    docs/DEMO_APPROACHES.md):"
echo "    (a) On THIS box with a local mic (if the machine has audio hardware):"
echo "          set -a; source .env; set +a"
echo "          python ${REPO_ROOT}/scripts/run_demo.py"
echo "    (b) Headless box (e.g. Vast.ai): drive it from your laptop's browser."
echo "          One offline turn:  python ${REPO_ROOT}/scripts/demo_offline_turn.py \\"
echo "                               --in-audio you.wav --out reply.wav"
echo "          Or run the laptop UI (scripts/voice_ui_server.py) — see README."
