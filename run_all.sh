#!/usr/bin/env bash
# One command, start to finish. Every stage is resumable: re-running skips finished work.
#   GPU=1 ./run_all.sh            everything
#   GPU=1 ./run_all.sh prep|whisper|parrotlet|finish     one lane
set -uo pipefail
cd "$(dirname "$0")"; export CUDA_VISIBLE_DEVICES="${GPU:-0}" TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=.venv/bin/python; M="$PY scripts/04_run_models.py"; LANE="${1:-all}"
run() { echo "[$(date +%T)] $*"; "$@" 2>&1 | grep --line-buffered -v -a -E 'NeMo [IW]|Streaming Steps|warn|^\s*$|past_key_values|postprocessing' | grep --line-buffered -a -E 'DONE|Error|error|Traceback|File|clips|^(diar|ctc) ' ; }
setup() { [ -x $PY ] || scripts/00_setup.sh; $PY scripts/01_download.py; [ -f data/items/eka.jsonl ] || $PY scripts/02_prepare_real.py; [ -f data/items/nospeech.jsonl ] || $PY scripts/03_make_clinicmix.py; }
prep() { run $M clean; run $M vad --var raw; run $M vad --var clean; prepgpu; run $M diar --var clean --sets clinicmix nospeech; run $M emb --var clean --sets clinicmix nospeech; }
prepgpu() { run $M diar --var raw; run $M emb --var raw; run $M ctc; }
whisper() { run $M asr --asr whisper --plan B.raw.raw; run $M asr --asr whisper --plan A; }  # no ceiling run: too slow, Parrotlet provides it
parrotlet() { run $M asr --asr parrotlet --plan B.raw.raw; run $M asr --asr parrotlet --plan A
              for p in B.clean.raw B.raw.clean B.clean.clean; do run $M asr --asr parrotlet --plan $p --sets clinicmix nospeech; done
              run $M asr --asr parrotlet --plan O --sets clinicmix diarbench; }
finish() { run $PY scripts/05_features.py; run $PY scripts/05_features.py --asr parrotlet --plans B.clean.raw B.raw.clean B.clean.clean --sets clinicmix nospeech
           [ -f config/frozen.json ] || $PY scripts/06_evaluate.py tune; $PY scripts/06_evaluate.py test; $PY scripts/07_report.py; $PY scripts/08_demo.py; }
case $LANE in all) setup; prep; whisper; parrotlet; finish;; *) $LANE;; esac
echo "LANE_DONE $LANE"
