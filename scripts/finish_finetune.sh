#!/usr/bin/env bash
# Everything left of the fine-tuning experiment, in order. Resumable: finished models and outputs are skipped.
#   GPU=0 scripts/finish_finetune.sh > logs/finish_finetune.log 2>&1
# Never re-run "09_finetune.py split": the train / held-out splits are fixed in config/finetune_<lang>.json.
cd "$(dirname "$0")/.."; mkdir -p logs
export CUDA_VISIBLE_DEVICES=${GPU:-0} TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=.venv/bin/python
for L in kn hi; do      # 1. train any model that is missing: first fine-tune, then the one with 300 empty-transcript noise clips
  [ -f models/iisc_${L}_ft/train_log.json ]  || $PY scripts/09_finetune.py train --lang $L || exit 1
  [ -f models/iisc_${L}_ftn/train_log.json ] || FT_NEG=300 FT_MICRO=4 $PY scripts/09_finetune.py train --lang $L || exit 1
done
for L in kn hi; do      # 2. transcripts with the fixed decoding, for every IISc model (untrained, fine-tuned, fine-tuned + noise)
  for a in iisc_$L iisc_${L}_ft iisc_${L}_ftn; do
    pl="B.raw.raw A O"; [ $a = iisc_${L}_ftn ] && pl="B.raw.raw A"
    scripts/rerun_iisc.sh $a "$pl"
  done
done
for L in kn hi; do      # 3. guard evidence, then scores (results/finetune_<lang>.md)
  $PY scripts/05_features.py --asr iisc_$L iisc_${L}_ft iisc_${L}_ftn --plans A B.raw.raw O --sets diarbench clinicmix nospeech
  $PY scripts/10_finetune_eval.py --lang $L > logs/ft_eval_$L.log 2>&1 && echo "scored $L"
done
echo FINISH_FINETUNE_DONE
