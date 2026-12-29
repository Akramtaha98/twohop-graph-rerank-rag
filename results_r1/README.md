# Revision runs (R1), one NVIDIA H200 (GPU 0)

Code: this branch. Environment: `pip_freeze.txt`, `gpu.txt`. Run scripts: `code/run_r1_par.sh`, `code/run_r1_latency.sh` (paths are specific to the server used).

- `tb0/`: title-bonus-zero ablation (HotpotQA sample C, 2WikiMultiHopQA, MuSiQue)
- `mhrag/`, `mhrag_blind/`: MultiHop-RAG, with and without titles
- `timing_1k.json`: latency, 9,760 passages
- `clean_latency/`: latency at 66,635 and 500,002 passages, with no other job of ours running

An earlier latency pass at the two larger sizes shared the GPU with another job and is not included.
