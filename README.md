<div align="center">

# Two-Hop Graph Re-Ranking for Multi-Hop RAG

**A passage–entity graph that helps a dense retriever find the second supporting passage. No LLM calls at indexing time; query latency is reported separately.**

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23448996.svg)](https://doi.org/10.5281/zenodo.23448996)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![GPU](https://img.shields.io/badge/run%20on-NVIDIA%20H200-76b900)

*Code and per-question results for* **"LLM-Free Entity-Graph Re-Ranking for Multi-Hop Retrieval: What Drives the Gain and Where It Fails"** *(manuscript under review)*

</div>

---

## At a glance

- Dense retrievers score each passage alone, so they often miss the **second** passage of a multi-hop question.
- A **passage-entity graph** (rule-based + spaCy NER, **no LLM**) is built offline. After the first hop, only passages **linked to the first-hop passage** get a score boost. A small **question-type gate** skips comparison questions.
- On the confirmatory set (751 HotpotQA questions unused in development) the gated method raises **All@5 from 70.3% to 80.3%** (+10.0 points, 95% CI 7.2 to 12.8).
- The **title link** is a major source of the gain on HotpotQA, and a tuned SPRIG-style baseline is **not significantly different** from the method.
- It **fails** without informative titles and on a news benchmark.

*All@5 = share of questions whose supporting passages are all in the top five.*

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

## Results

### Confirmatory set (n = 751)

| Comparison, All@5 % | Difference | 95% interval | Holm p |
|---|---:|---:|---:|
| Gated two-hop (80.3) vs dense (70.3) | +10.0 | +7.2 to +12.8 | < 0.001 |
| TitleLink (81.4) vs dense | +11.1 | +8.6 to +13.5 | < 0.001 |
| Two-hop (78.2) vs dense | +7.9 | +4.8 to +11.1 | < 0.001 |
| Cross-encoder (79.9) vs dense | +9.6 | +6.9 to +12.3 | < 0.001 |
| TitleLink vs gated two-hop | +1.1 | -1.2 to +3.3 | 0.86 |

### Four evaluation sets

All@5 %, BGE-small, 1,000 questions per set. Method settings were tuned on HotpotQA **train** only and then frozen.

| System | HotpotQA A | HotpotQA B | 2Wiki | MuSiQue |
|---|---:|---:|---:|---:|
| Dense (BGE-small) | 70.2 | 69.8 | 38.2 | 15.3 |
| Two-hop | 78.6 | 80.3 | 59.4 | 21.6 |
| Two-hop + gate | 79.6 | 81.6 | 60.5 | 21.8 |
| TitleLink | 82.3 | 81.6 | **75.2** | 16.5 |
| Cross-encoder, dense top-20 | 81.2 | 81.0 | 38.7 | 18.0 |
| Cross-encoder, gated two-hop top-20 | **85.7** | **86.6** | 47.4 | 22.8 |
| SPRIG-style, tuned *(re-implementation)* | 82.1 | 80.1 | 62.4 | **23.3** |
| LinearRAG-style, tuned *(re-implementation)* | 74.9 | 75.0 | 45.5 | 19.0 |

The tuned baselines were added at revision (post hoc). The SPRIG-style and LinearRAG-style systems are simplified re-implementations, not the authors' code.

## Where it stops working

Sample C (1,000 HotpotQA dev questions not used for tuning), All@5 %:

| Pool | Titles | Dense | TitleLink | TitleLink + gate | Two-hop | Two-hop + gate |
|---|---|---:|---:|---:|---:|---:|
| 66,635 | real | 59.6 | 71.3 | **72.0** | 67.4 | 71.7 |
| 66,635 | blind | 57.4 | 57.4 | 57.4 | 56.8 | 56.8 |
| 500,002 | real | 47.4 | 46.5 | 52.6 | 50.3 | **57.4** |
| 500,002 | blind | 45.2 | 45.2 | 45.2 | 37.5 | 37.5 |

- **Scale:** at 500,002 passages only the two gated variants keep a significant gain over dense retrieval.
- **Blind titles** (every title replaced by `doc_<i>`): the gain disappears, and at 500k the two-hop re-ranker is worse than dense.
- **News (MultiHop-RAG, 2,255 questions):** passage-level All@5 is 16.5 for BM25, 5.7 for dense, 1.0 for two-hop and 0.3 for TitleLink.

**Use it only on corpora whose passages carry an informative entity title.**

## Latency

Mean ms per question, one H200 NVL, one query at a time:

| System | 66,635 passages | 500,002 passages |
|---|---:|---:|
| Dense | 6 | 21 |
| TitleLink | 10 | 54 |
| TitleLink + gate | 10 | 58 |
| Two-hop | 28 | 105 |
| Two-hop + gate | 23 | 92 |

A separate, instrumented run gives per-component times with its own totals (for example 77.6 ms for two-hop at 500k): [`results_r1/latency_breakdown_clean/`](results_r1/latency_breakdown_clean).

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r code/requirements.txt
python -m spacy download en_core_web_sm
cd code && python -m unittest discover -s tests
```

## Reproduce

<details>
<summary><b>Reproduce every experiment</b> (one machine, NVIDIA H200 NVL)</summary>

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
<summary><b>Regenerate tables and figures</b></summary>

```bash
cd code; H=../results
python -m kgrag.make_tables --runs "HotpotQA=$H/hotpot" --eval "SampleA=$H/eval_v2_seed0" "SampleB=$H/eval_v2_seed1" \
  --signif "HotpotQA (sample A)=$H/hotpot" "HotpotQA (sample B)=$H/eval_v2_seed1" \
  --tuned $H/tuned.json --tuned2 $H/tuned2.json --out ../paper
python -m kgrag.extended --hotpot $H/hotpot --a $H/eval_v2_seed0 --b $H/eval_v2_seed1 --wiki $H/eval_2wiki --musique $H/eval_musique --out ../paper
python -m kgrag.analysis --a $H/eval_v2_seed0 --b $H/eval_v2_seed1 --out ../paper
python -m kgrag.report_controls --dir ../results/controls --out ../paper --timing "Gpu small=$H/timing_h200_1k.json" "Gpu full=$H/timing_h200_full.json"
python -m kgrag.report_gpu --res $H --out ../paper
python -m kgrag.report_r6 --res $H --out ../paper
python -m kgrag.report_scale --res ../results_h200/scale500k --out ../results_h200/scale500k/tables
python -m kgrag.make_figures --res $H --out ../paper/figs
python check_review3.py claims   # also: related cover build sampleids
```

Every table and number in the paper is generated from the stored per-question files.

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
paper/            LaTeX tables and figures; main.tex is an EARLIER DRAFT, not the submitted manuscript
```

## Setup

| Item | Value |
|---|---|
| Hardware | NVIDIA H200: original runs on a rented H200 (`results/gpu.txt`), revision runs on an H200 NVL server (`results_r1/gpu.txt`) |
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

**Paper** (manuscript under review; this entry will be updated on publication):

```bibtex
@unpublished{zeyad2026twohop,
  title  = {{LLM}-Free Entity-Graph Re-Ranking for Multi-Hop Retrieval:
            What Drives the Gain and Where It Fails},
  author = {Zeyad, Akram Taha and Sultan, Nagham A. and Soliman, Naglaa F. and
            Algarni, Abeer D. and Ahmed, Amjed A.},
  year   = {2026},
  note   = {Manuscript under review}
}
```

**Code and results** (archived on Zenodo; versions are listed on the [record](https://doi.org/10.5281/zenodo.23448996)):
The DOI above (10.5281/zenodo.23448996) covers all versions and resolves to the newest one. The revised manuscript refers to version 1.4.1.

```bibtex
@software{zeyad2026twohopcode,
  title  = {Two-Hop Graph Re-Ranking for Multi-Hop {RAG}: Code and Per-Question Results},
  author = {Zeyad, Akram Taha},
  year   = {2026},
  url    = {https://github.com/Akramtaha98/twohop-graph-rerank-rag},
  doi    = {10.5281/zenodo.23448996}
}
```

## License

MIT. See [LICENSE](LICENSE).
