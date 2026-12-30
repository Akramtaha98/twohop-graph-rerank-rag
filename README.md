# Two-Hop Graph Re-Ranking for Multi-Hop RAG

[![DOI](https://zenodo.org/badge/1404468888.svg)](https://zenodo.org/badge/latestdoi/1404468888)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)

A passage-entity graph that helps a dense retriever find the second supporting passage of a multi-hop question, with no LLM calls at indexing time. This repository holds the code and the per-question result files.

## How it works

```mermaid
flowchart LR
    Q[Question] --> D[Dense top-m<br/>first hop]
    D --> E[Expand query with<br/>first-hop passage]
    G[(Passage-entity graph<br/>built offline)] --> N[Graph neighbours via<br/>bridge entities]
    D --> N
    E --> S[Second dense scoring<br/>restricted to neighbours<br/>+ title bonus]
    N --> S
    S --> R[Re-ranked top-k]
    Q --> T{Gate:<br/>comparison question?}
    T -- yes --> K[Keep dense ranking]
    T -- no --> R
```

| Variant | What it is |
|---|---|
| **Two-hop + gate** | graph-restricted boost from the expanded query, plus a title bonus; gate skips comparison questions |
| **TitleLink** | graph + title match only, no expanded query (a control that turned out to be strong) |
| Baselines | dense (BGE), BM25+dense fusion, question-title boost, SPRIG-like and LinearRAG-like re-implementations, cross-encoder |

Use it on corpora whose passages carry an informative entity title: the gain disappears when titles are removed, and the method underperforms dense retrieval on a news benchmark (MultiHop-RAG).

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r code/requirements.txt
python -m spacy download en_core_web_sm
cd code && python -m unittest discover -s tests
```

## Reproduce

<details>
<summary><b>Reproduce every experiment</b> (one machine, NVIDIA H200)</summary>

```bash
bash run_h200_all.sh            # tuning on train, all systems on the four sets, answers, controls, coverage, scale, latency
bash run_h200_fix.sh            # full tuning grid (records the train tie) + main HotpotQA run with all baselines
bash run_h200_abl.sh            # retrieval-only ablations of the earlier PPR hybrid
bash run_h200_r6.sh             # extra baselines, BGE-base/large, untouched sample C
bash run_h200_scale500k_par.sh  # 500,002-passage pool + blind-title control (one configuration per GPU)
```

Each script writes a tarball of its results. HotpotQA, 2WikiMultiHopQA and MuSiQue are downloaded from the Hugging Face hub at run time; no external API is used.

</details>

<details>
<summary><b>Regenerate tables and figures</b> (written to <code>out/</code>)</summary>

```bash
cd code; H=../results
python -m kgrag.make_tables --runs "HotpotQA=$H/hotpot" --eval "SampleA=$H/eval_v2_seed0" "SampleB=$H/eval_v2_seed1" \
  --signif "HotpotQA (sample A)=$H/hotpot" "HotpotQA (sample B)=$H/eval_v2_seed1" \
  --tuned $H/tuned.json --tuned2 $H/tuned2.json --out ../out
python -m kgrag.extended --hotpot $H/hotpot --a $H/eval_v2_seed0 --b $H/eval_v2_seed1 --wiki $H/eval_2wiki --musique $H/eval_musique --out ../out
python -m kgrag.analysis --a $H/eval_v2_seed0 --b $H/eval_v2_seed1 --out ../out
python -m kgrag.report_controls --dir ../results/controls --out ../out --timing "Gpu small=$H/timing_h200_1k.json" "Gpu full=$H/timing_h200_full.json"
python -m kgrag.report_gpu --res $H --out ../out
python -m kgrag.report_r6 --res $H --out ../out
python -m kgrag.report_scale --res ../results_h200/scale500k --out ../out/scale500k
python -m kgrag.make_figures --res $H --out ../out/figs
```

Tables and numbers are generated from the stored per-question files.

</details>

<details>
<summary><b>Revision experiments</b></summary>

| What | Code | Results |
|---|---|---|
| Blind-title x graph-link control | `code/run_r1_controls.sh` | `results_r1/blind_factorial/` |
| Tuned baselines, wider SPRIG grid | `code/run_r1_more.sh` | `results_r1/tuned_*` |
| Paired comparison with tuned baselines | `cd code && python -m kgrag.r1_table7` | printed |
| Latency breakdown | `code/run_r1_more_clean.sh` | `results_r1/latency_breakdown_clean/` |
| News: harmed questions | `cd code && python r1_harmful.py` | writes `results_r1/mhrag/harmful_*.json` |
| Confirmatory set, gate behaviour, evidence coverage | `python code/analysis/reanalysis.py . <hotpot_dev.parquet>` | `code/analysis/reanalysis_output.txt` |
| Title-free gains, title-bonus vs graph titles, gated TitleLink evidence counts | `python code/analysis/revision_checks.py` | `code/analysis/revision_checks_output.txt` |

The run scripts contain settings specific to the server used.

</details>

## Repository layout

```
code/kgrag/       graph, retrievers, baselines, generation, metrics, table and figure generation
code/analysis/    re-analyses of the saved per-question files
code/tests/       unit tests
results/          tuned hyper-parameters, summaries and per-question files
results_h200/     500k-pool and blind-title runs
results_r1/       revision runs
```

## Setup

| Item | Value |
|---|---|
| Hardware | NVIDIA H200: original runs on an H200 SXM rented from RunPod, revision runs on a second H200 server (logs in `results/gpu.txt`, `results_r1/gpu.txt`) |
| Dense encoder | `BAAI/bge-small-en-v1.5` (also BGE-base and BGE-large) |
| Cross-encoder | `BAAI/bge-reranker-base` |
| Generator | `Qwen/Qwen2.5-1.5B-Instruct` |
| NER | spaCy `en_core_web_sm` + rule-based capitalised spans |
| Method settings (frozen) | m = 3, γ = 0.3, title bonus 0.5, τ = 0.1 |

## Protocol notes

- Hyper-parameters of the method were chosen on HotpotQA **train** only (`results/tuned*.json`). (m=2, γ=0.2) and (m=3, γ=0.3) tie at 85.8% on train; the setting frozen before evaluation (m=3, γ=0.3) was kept.
- Samples A and B were reused during development. The 751-question confirmatory set was designated at revision, after methods and settings were frozen.
- Official LinearRAG, HippoRAG 2 and MDR were not run.
- We do **not** claim reduced hallucination.
- Pools are built from dataset paragraphs, not a Wikipedia-scale index.

## Citation

```bibtex
@software{zeyad2026twohopcode,
  title   = {Two-Hop Graph Re-Ranking for Multi-Hop {RAG}: Code and Per-Question Results},
  author  = {Zeyad, Akram Taha},
  year    = {2026},
  version = {1.5.0},
  url     = {https://github.com/Akramtaha98/twohop-graph-rerank-rag}
}
```

Archived versions and their DOIs are listed on [Zenodo](https://zenodo.org/badge/latestdoi/1404468888).

The accompanying manuscript, *LLM-Free Entity-Graph Re-Ranking for Multi-Hop Retrieval: What Drives the Gain and Where It Fails* (Zeyad, Sultan, Soliman, Algarni, Ahmed), is under review.

## License

MIT. See [LICENSE](LICENSE).
