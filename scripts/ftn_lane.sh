#!/usr/bin/env bash
# Follow-up: fine-tune again with 300 empty-transcript noise clips (config/finetune_noise_rule.md), then evaluate. Languages in turn.
cd "$(dirname "$0")/.."; export CUDA_VISIBLE_DEVICES=${GPU:-0} TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True FT_NEG=300 FT_MICRO=4
PY=.venv/bin/python; M="$PY scripts/04_run_models.py"
for L in "$@"; do
  a=iisc_${L}_ftn
  [ -f models/$a/train_log.json ] || $PY scripts/09_finetune.py train --lang $L || continue
  for plan in B.raw.raw A; do $M asr --asr $a --plan $plan --sets diarbench clinicmix nospeech --skip config/finetune_$L.json 2>&1 | grep -a -E 'DONE|Error|Traceback' | tail -n 3; done
  $PY scripts/05_features.py --asr $a --plans A B.raw.raw --sets diarbench clinicmix nospeech
  echo "FTN_DONE $L"
done
echo FTN_ALL_DONE
