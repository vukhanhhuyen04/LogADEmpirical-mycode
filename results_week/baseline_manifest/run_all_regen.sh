#!/bin/bash
# Regenerates per-window predictions for every baseline row that has a checkpoint (inference only).
cd "$(dirname "$0")/../.." || exit 1
PY="${PY:-python3}"
mkdir -p results_week/baseline_manifest/logs
for ds_model in "bgl deeplog" "bgl loganomaly" "bgl logrobust" "bgl cnn" "tbird deeplog" "tbird logrobust" "tbird cnn" "tbird loganomaly"; do
  set -- $ds_model
  $PY results_week/baseline_manifest/regen_predictions.py --dataset $1 --model $2 2>&1 | tr '\r' '\n' | grep -v "processed\|it/s\]" > results_week/baseline_manifest/logs/$1_$2.log
done
touch results_week/baseline_manifest/logs/ALL_DONE
for ds in bgl tbird; do $PY results_week/baseline_manifest/regen_plelog.py --dataset $ds 2>&1 | grep -E "recomputed|original" > results_week/baseline_manifest/logs/${ds}_plelog.log; done
