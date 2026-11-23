#!/usr/bin/env bash
# Title-bonus-zero ablation for the paper: graph-restricted query expansion with tb=0 (no title bonus).
# Same encoder, first-hop set (m=3) and frozen settings as the other systems; retrieval only, ~1 h on one GPU.
# Run from code/ with the venv active:   CUDA_VISIBLE_DEVICES=0 bash run_tb0_ablation.sh
# Then compare All@5 of "two_hop_tb0" with "two_hop" (tb=0.5), "titlelink" and "dense" (paired bootstrap, as in the paper).
set -euo pipefail
cd "$(dirname "$0")"
export TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
R=${RESULTS:-../results_tb0}; NER=${NER:-both}
B0="ner=$NER,m=3,gamma=0.3,tb=0.0"; B5="ner=$NER,m=3,gamma=0.3,tb=0.5"; T="ner=$NER,m=3,gamma=1.0,tb=0.5,mode=title_only"
SYS=(dense "two_hop_tb0:hybrid2:$B0" "two_hop_tb0_gate:hybrid2:$B0,gate=titles" "two_hop:hybrid2:$B5" "titlelink:hybrid2:$T")
run() { python -m kgrag.run --dataset "$1" --n 1000 --seed "$2" --dense bge --ner "$NER" --generator none --out "$3" --systems "${SYS[@]}"; }
run hotpot 0 $R/hotpotA      # sample A
run hotpot 1 $R/hotpotB      # sample B
run hotpot 2 $R/hotpotC      # sample C (clean)
run 2wiki 0 $R/2wiki
run musique 0 $R/musique
echo DONE
