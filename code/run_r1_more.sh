#!/usr/bin/env bash
# Wider SPRIG grid, then per-component latency. GPU 0 only. Run from code/ with the venv active.
set -uo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES=0 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
mkdir -p ../logs
step() { n=$1; shift; echo "START $n $(date)"; if nice -n 10 "$@" > ../logs/$n.log 2>&1; then echo "OK $n $(date)"; else echo "FAIL $n $(date)"; fi; }
step tuned_sprig_wide python -m kgrag.r1_more sprigwide --out ../results_r1/tuned_sprig_wide
step latency_breakdown python -m kgrag.r1_more breakdown --pool_size 500000 --cache ../cache --out ../results_r1/latency_breakdown
echo MORE_FINISHED
