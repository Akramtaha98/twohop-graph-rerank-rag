#!/usr/bin/env bash
# Latency breakdown with the encoder on CPU (GPU hidden). Starts after the GPU breakdown ends. Run from code/ with the venv active.
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES= TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
while ! grep -q MORE_FINISHED ../logs/run_r1_more.log; do sleep 30; done
echo "START cpu $(date)"; uptime; nproc
python -m kgrag.r1_more breakdown --pool_size 500000 --cache ../cache --out ../results_r1/latency_breakdown_cpu > ../logs/latency_breakdown_cpu.log 2>&1 && echo "OK cpu $(date)" || echo "FAIL cpu $(date)"
uptime
