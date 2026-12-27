#!/usr/bin/env bash
set -eu
mkdir -p runs
run_ssdd() {
  python audit.py SSDD
  python -u train.py >runs/ssdd.log 2>&1
}
run_hrsid() {
  python audit.py HRSID
  python -u train.py --dataset HRSID --size 512 --batch 32 --lr .00035 --epochs 12 --run runs/hrsid --init runs/ssdd/ema.pt "$@" >>runs/hrsid.log 2>&1
}
case "${1:-all}" in
  all) run_ssdd; run_hrsid ;;
  ssdd) run_ssdd ;;
  hrsid) run_hrsid ;;
  resume) run_hrsid --resume ;;
esac
