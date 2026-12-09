#!/usr/bin/env bash
# autopilot.sh LANE : run a model lane until it is complete.  autopilot.sh finish : wait for both lanes, then tune, test, report, demo.
cd "$(dirname "$0")/.."; export GPU="${GPU:-1}"; mkdir -p logs
case $1 in
  parrotlet|whisper)
    rm -f logs/$1.lane_done
    [ $1 = whisper ] && CUDA_VISIBLE_DEVICES=$GPU .venv/bin/python scripts/04_run_models.py ctc > logs/ctc.log 2>&1
    for i in 1 2 3; do ./run_all.sh $1 >> logs/$1.log 2>&1; done; touch logs/$1.lane_done;;
  finish)
    until [ -f logs/parrotlet.lane_done ] && [ -f logs/whisper.lane_done ]; do sleep 30; done
    if .venv/bin/python scripts/check_complete.py > logs/complete.log 2>&1; then ./run_all.sh finish > logs/finish.log 2>&1; echo FINISH_ENDED >> logs/finish.log
    else echo "INCOMPLETE: not tuning; see logs/complete.log" > logs/finish.log; fi;;
esac
