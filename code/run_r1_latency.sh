#!/usr/bin/env bash
# Clean latency re-run on GPU 0. Waits until the main queue and tallip_rerun jobs have been gone for 5 minutes.
cd /home/akram/twohop-r1
source .venv/bin/activate
export HOME=/home/akram HF_HOME=/home/akram/hf_cache PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=0 TOKENIZERS_PARALLELISM=false
unset PYTHONPATH
R=/home/akram/twohop-r1/results_r1/clean_latency; mkdir -p $R
step() { n=$1; shift; echo "=== START $n $(date)"; uptime; if "$@" > ../logs/$n.log 2>&1; then echo "=== OK $n $(date)"; else echo "=== FAIL $n $(date)"; fi; uptime; }
cd code
step clean_full python -m kgrag.timing --n 1000 --pool_questions 7405 --repeats 3 --warmup 10 --ce --cache ../cache --out $R/timing_full.json
step clean_500k python -m kgrag.scale500k --pool_size 500000 --also_dev_pool --only 500k_std,66k_std --cache ../cache --out $R/scale500k --check_ids ../results/eval_v2_seed2/dense.jsonl
echo LATENCY_FINISHED
