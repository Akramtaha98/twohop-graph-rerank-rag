#!/usr/bin/env bash
# Repeat the latency breakdown once GPU 0 has had no other large job for 5 minutes. Run from code/ with the venv active.
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES=0 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
busy() { nvidia-smi -i 0 --query-compute-apps=used_memory --format=csv,noheader,nounits | awk '$1>1000{f=1} END{exit !f}'; }
quiet=0
while [ $quiet -lt 5 ]; do sleep 60; if busy; then quiet=0; else quiet=$((quiet+1)); fi; done
echo "START clean $(date)"
python -m kgrag.r1_more breakdown --pool_size 500000 --cache ../cache --out ../results_r1/latency_breakdown_clean > ../logs/latency_breakdown_clean.log 2>&1 && echo "OK clean $(date)" || echo "FAIL clean $(date)"
