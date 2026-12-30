# Revision runs (R1), one NVIDIA H200 (GPU 0)

Code: this repository. Environment: `pip_freeze.txt`, `gpu.txt`. Run scripts: `code/run_r1_par.sh`, `code/run_r1_latency.sh` (paths are specific to the server used).

- `tb0/`: title-bonus-zero ablation (HotpotQA sample C, 2WikiMultiHopQA, MuSiQue)
- `mhrag/`, `mhrag_blind/`: MultiHop-RAG, with and without titles
- `timing_1k.json`: latency, 9,760 passages
- `clean_latency/`: latency at 66,635 and 500,002 passages, with no other job of ours running

An earlier latency pass at the two larger sizes shared the GPU with another job and is not included.

## Second set of revision runs
- `blind_factorial/`: blind-title x graph-link control. `tb0_matched/`: title bonus set to zero, matched settings.
- `tuned_baselines/`: first tuned SPRIG-style and LinearRAG-style runs. `tuned_sprig_wide/`: wider SPRIG grid (900 settings), which supersedes the first tuned SPRIG.
- `latency_breakdown_clean/`: per-component latency, with no other compute job on GPU 0 when the run started (the server is shared). **These are the values in the paper.**
- `latency_breakdown/`: an earlier run made while GPU 0 was busy; superseded, do not quote.
- Reproduce the paired comparison: `cd code && python -m kgrag.r1_table7`
