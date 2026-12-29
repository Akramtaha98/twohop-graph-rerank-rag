#!/usr/bin/env bash
# Blind-title x graph-link control, then baseline tuning. GPU 0 only. Run from code/ with the venv active.
set -uo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES=0 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
mkdir -p ../logs
for t in "blind blind_factorial" "tune tuned_baselines"; do
  set -- $t
  echo "START $1 $(date)"
  if nice -n 10 python -m kgrag.r1_controls $1 --out ../results_r1/$2 > ../logs/$2.log 2>&1; then echo "OK $1 $(date)"; else echo "FAIL $1 $(date)"; fi
done
echo CONTROLS_FINISHED
