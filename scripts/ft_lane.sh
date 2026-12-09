#!/usr/bin/env bash
# Option B for one language: train, then run untrained and fine-tuned models over everything needed to score them.
cd "$(dirname "$0")/.."; mkdir -p logs; L=${1:-kn}; export CUDA_VISIBLE_DEVICES=${GPU:-0} TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=.venv/bin/python; M="$PY scripts/04_run_models.py"; S="--sets diarbench clinicmix nospeech --skip config/finetune_$L.json"
[ -f models/iisc_${L}_ft/train_log.json ] || $PY scripts/09_finetune.py train --lang $L || exit 1
for plan in B.raw.raw A O; do for a in iisc_${L}_ft iisc_$L; do
  [ $plan = O ] && SS="--sets diarbench clinicmix --skip config/finetune_$L.json" || SS="$S"
  $M asr --asr $a --plan $plan $SS 2>&1 | grep -a --line-buffered -E 'DONE|Error|Traceback|clips' | tail -n 3; done; done
$PY scripts/05_features.py --asr iisc_${L}_ft iisc_$L --plans A B.raw.raw O --sets diarbench clinicmix nospeech
$PY scripts/10_finetune_eval.py --lang $L > logs/ft_eval_$L.log 2>&1
echo FT_LANE_DONE $L
