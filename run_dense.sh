#!/usr/bin/env bash
# Start with the 50-epoch holdout checkpoint and the HRSID parquet/image files.
set -euo pipefail
case "${1:-help}" in
  train)
    python audit.py HRSID
    mkdir -p runs/dense
    cp runs/hrsid_opt/ema.pt runs/dense/ema.pt
    python dense_infer.py --diverse --sizes 800 640 1024
    python dense_policy.py runs/dense/val_*_1.pt
    python dense_cache.py
    python dense_roi.py
    python tune_roi.py
    python dense_train.py
    ;;
  select)
    for n in 04 08 12; do
      run=runs/dense_ft/e$n
      python dense_infer.py --out "$run" --weights "$run/ema.pt" --sizes 640 --diverse
      python tune_roi.py --root "$run"
      python dense_policy.py "$run"/val_*_1.pt
    done
    python single_ship.py --select runs/dense runs/dense_ft/e{04,08,12} --run runs/single
    python single_ship.py --select runs/dense runs/dense_ft/e{04,08,12} --size 640 --run runs/single640
    ;;
  refit)
    shift
    python dense_train.py --refit --epochs 4 --lr .00004 --seed 141 --init runs/single/ema.pt --run runs/single_full "$@"
    python refit_plan.py runs/single runs/single_full
    ;;
  test)
    for r in runs/single runs/single640 runs/single_full; do
      python single_ship.py --run "$r" --test
    done
    ;;
  *)
    echo 'Usage: bash run_dense.sh {train|select|refit [--resume]|test}'
    exit 2
    ;;
esac
