#!/usr/bin/env bash
# Creates .venv with everything the pipeline needs. Safe to re-run.
set -euo pipefail
cd "$(dirname "$0")/.."
export UV_CACHE_DIR="$PWD/.uv-cache" UV_LINK_MODE=hardlink UV_HTTP_TIMEOUT=600 UV_CONCURRENT_DOWNLOADS=4
BASEPY="$(command -v python3)"
"$BASEPY" -m uv --version >/dev/null 2>&1 || "$BASEPY" -m pip install --user -q uv
UV="$BASEPY -m uv"
[ -d .venv ] || $UV venv --python 3.11 .venv
PY="$PWD/.venv/bin/python"          # always install here, never into the caller's environment
pipi() { for i in 1 2 3 4 5 6; do $UV pip install --python "$PY" "$@" && return 0; echo "retry $i"; sleep 10; done; return 1; }
pipi torch==2.7.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu126
pipi "transformers>=4.52,<5" accelerate "nemo_toolkit[asr]>=2.4,<2.6" \
  meeteval silero-vad pyroomacoustics soundfile librosa pandas "pyarrow>=15,<21" pytest huggingface_hub \
  indic-nlp-library rapidfuzz matplotlib requests
"$PY" -c "import torch;print('torch',torch.__version__,'cuda',torch.cuda.is_available())"
$UV pip freeze --python "$PY" > requirements.lock.txt
echo SETUP_DONE
