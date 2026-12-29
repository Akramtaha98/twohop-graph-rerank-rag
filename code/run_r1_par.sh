#!/usr/bin/env bash
# Revision runs, GPU 0 only. Phase 1: accuracy runs in parallel. Phase 2: latency runs one at a time (nothing else running).
cd /home/akram/twohop-r1
source .venv/bin/activate
export HOME=/home/akram HF_HOME=/home/akram/hf_cache PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=0 TOKENIZERS_PARALLELISM=false
unset PYTHONPATH
R=/home/akram/twohop-r1/results_r1; L=/home/akram/twohop-r1/logs; mkdir -p $R/tb0 $L cache
step() { n=$1; shift; echo "=== START $n $(date)"; if "$@" > $L/$n.log 2>&1; then echo "=== OK $n $(date)"; else echo "=== FAIL $n $(date)"; fi; }
cd code
B0="ner=both,m=3,gamma=0.3,tb=0.0"; B5="ner=both,m=3,gamma=0.3,tb=0.5"; T="ner=both,m=3,gamma=1.0,tb=0.5,mode=title_only"
CORE=(bm25 dense "two_hop:hybrid2:$B5" "two_hop_gate:hybrid2:$B5,gate=titles" "titlelink:hybrid2:$T" "ce_dense:ce:top=20" "ce_gate:ce_h2:$B5,gate=titles,top=20" sprig:spriglike linear:linearlike "qtitle:qtitle:tb=0.5,ner=both" oracle)
tb0() { python -m kgrag.run --dataset $1 --n 1000 --seed $2 --dense bge --ner both --generator none --out $R/tb0/$3 --systems dense "two_hop_tb0:hybrid2:$B0" "two_hop_tb0_gate:hybrid2:$B0,gate=titles" "two_hop:hybrid2:$B5" "titlelink:hybrid2:$T"; }
mh() { python -m kgrag.run --dataset multihoprag --n 100000 --seed 0 --dense bge --ner both --generator none --out $R/$1 --systems "${CORE[@]}"; }
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
step tb0_hotpotC tb0 hotpot 2 hotpotC &
step tb0_2wiki   tb0 2wiki 0 2wiki &
step tb0_musique tb0 musique 0 musique &
step mhrag       mh mhrag &
step mhrag_blind env KG_BLIND_TITLES=1 bash -c "$(declare -f mh); $(declare -p CORE R); mh mhrag_blind" &
wait
unset OMP_NUM_THREADS MKL_NUM_THREADS
step mhrag_report python -m kgrag.rank_report --dataset multihoprag --n 100000 --dir $R/mhrag --systems dense bm25 two_hop two_hop_gate titlelink ce_dense ce_gate sprig linear --latex $R/mhrag/table.tex
step timing1k   python -m kgrag.timing --n 1000 --repeats 5 --warmup 10 --ce --cache ../cache --out $R/timing_1k.json
step timingfull python -m kgrag.timing --n 1000 --pool_questions 7405 --repeats 3 --warmup 10 --ce --cache ../cache --out $R/timing_full.json
step scale500k  python -m kgrag.scale500k --pool_size 500000 --also_dev_pool --also_blind --cache ../cache --out $R/scale500k --check_ids ../results/eval_v2_seed2/dense.jsonl
pip freeze > $R/pip_freeze.txt 2>/dev/null
nvidia-smi -i 0 --query-gpu=name,driver_version --format=csv,noheader > $R/gpu.txt
echo ALL_FINISHED
