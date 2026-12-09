#!/usr/bin/env bash
# Re-run one IISc model over the evaluation sets (after the decoding fix). Usage: rerun_iisc.sh iisc_kn_ft "B.raw.raw A O"
cd "$(dirname "$0")/.."; export CUDA_VISIBLE_DEVICES=${GPU:-0} TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
a=$1; L=$(echo $a | cut -d_ -f2)
for plan in $2; do
  [ $plan = O ] && S="--sets diarbench clinicmix" || S="--sets diarbench clinicmix nospeech"
  .venv/bin/python scripts/04_run_models.py asr --asr $a --plan $plan $S --skip config/finetune_$L.json 2>&1 | grep -a -E 'DONE|Error|Traceback' | tail -n 3
done; echo "RERUN_DONE $a"
