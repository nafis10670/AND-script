# Selective LLM Judgment for Author Name Disambiguation

Lab repository for the WhoIsWho **author name disambiguation (AND)** study: a Wu-style paper graph, then a **selective LLM post-merge judge**.

**Question.** After clustering papers that share a name, can an LLM decide which nearby clusters are the same person — without supervised retraining?

**Main result (official per-name macro F1, WhoIsWho na-v3 train, 160 names / 74,117 records).**

| ID | Method | P | R | F1 |
|----|--------|---|---|----|
| W1 | Our Wu-style graph + citations | 0.851 | 0.499 | **0.596** |
| R1 | Accept-all merge of the same gated pairs | 0.580 | 0.764 | 0.624 |
| T1 | Score-threshold judge on those pairs | 0.843 | 0.563 | 0.648 |
| **P1** | **Llama 3.3 judge on W1** (dual-signal, max 50 pairs/name) | 0.812 | 0.672 | **0.716** |
| S2 | LightGBM pairwise (LLM **not** attached) | 0.788 | 0.725 | 0.733 |
| U2 | SPECTER2 + HAC (LLM **not** attached) | 0.797 | 0.754 | 0.758 |
| SND | Official WhoIsWho SND-all, train-only (LLM **not** attached) | 0.848 | 0.953 | 0.885 |

P1 beats W1, R1, and T1 on the **same candidate pairs**, so the gain is judgment, not extra search. S2 / U2 / SND are stronger *starting* clusterings; the same plug-in judge has not been run on them with Llama 3.3 yet.

Full table with CIs: [`results/results/extended_baselines/evaluation/summary_macro.md`](results/results/extended_baselines/evaluation/summary_macro.md).

Do **not** quote `results/results/postmerge_study/summary.md` as the official score. That file is **global micro** F1 (W1 = 0.633, P1 = 0.719).

---

## What W1 actually is

W1 is **our reimplementation**, not Wu et al.’s released code.

It follows the hybrid graph in Wu, Wang & Evans, *Nature* 2019 (Methods: name-disambiguated WOS scholars), which itself follows Schulz et al., *EPJ Data Sci.* 2014:

1. For each atomic name, papers are nodes.
2. Edges if a weighted similarity ≥ θ (co-author, shared references, co-citation, plus small keyword/institution terms).
3. Connected components, then merge components that share an institution string.

WhoIsWho `train_pub.json` has **no reference lists**, so citations are filled from OpenAlex / Semantic Scholar (`v3/whoiswho_citations.pkl`). Default weights (citation arm): co-author 0.45, refs 0.28, co-citation 0.17, keywords 0.05, institution 0.05, θ ≈ 0.12.

---

## Repo map

| Path | Role |
|------|------|
| `whoiswho_wu_disambiguator.py` | W0 / W1 graph clustering |
| `whoiswho_fetch_citations.py` | Build `v3/whoiswho_citations.pkl` |
| `whoiswho_llm_postmerge.py` | LLM YES/NO merge on gated cluster pairs |
| `run_postmerge_study.py` | W0, W1, R1, P0, P1, A1–A3 |
| `run_extended_baseline_study.py` | T1, U2, S1, S2 + evaluation |
| `run_official_snd_baseline.py` | Official SND-all (needs `WhoIsWho/` toolkit) |
| `run_llm_on_baselines.py` | Same Llama judge on R1/T1/U2/S1/S2/SND |
| `evaluate_extended_study.py` | Official per-name macro + micro + bootstrap CIs |
| `v3/` | WhoIsWho na-v3 train (download `train_pub.json`; citations pickle is in git) |
| `WhoIsWho/` | Upstream toolkit used for SND |
| `results/results/` | Canonical full-run CSVs and official eval |
| `reu_symposium/` | 48×36 poster and 16:9 preview slide |
| `wu_disambiguator.py`, `muse_scorer_*.py` | Earlier DBLP / MuseScorer experiments (not the poster numbers) |

Detailed runbooks (kept from the original handoff):

- [`POSTMERGE_STUDY_README.md`](POSTMERGE_STUDY_README.md)
- [`EXTENDED_BASELINE_README.md`](EXTENDED_BASELINE_README.md)
- [`LLM_ON_BASELINES_README.md`](LLM_ON_BASELINES_README.md)
- [`PROFESSOR_README.md`](PROFESSOR_README.md)

---

## Setup

Python 3.10+, a few GB of disk, [Ollama](https://ollama.com/) only if you rerun LLM arms.

```bash
git clone https://github.com/IshfatAbrar/AND-script.git
cd AND-script
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

WhoIsWho publications JSON is **not** in git (169 MB, over GitHub’s file cap). Download it:

```bash
python download_whoiswho_data.py --out-dir v3
python run_benchmark.py --data-dir v3 --validate-only
```

Expected: `160 atomic names`, `73,835` papers in `train_pub.json`. Citation pickle `v3/whoiswho_citations.pkl` is already in the repo.

Copy `.env.example` to `.env` if you rebuild citations (`OPENALEX_MAILTO`, optional `OPENALEX_API_KEY`).

---

## Reproduce (or continue) the study

Smoke (3 names, skip LLM):

```bash
python run_postmerge_study.py --data-dir v3 --output-dir results/postmerge_study_smoke --limit-names 3 --skip-llm
```

Full post-merge matrix (many hours; P1 needs `ollama pull llama3.3`):

```bash
python run_postmerge_study.py --data-dir v3 --output-dir results/postmerge_study --skip-existing
```

Extended baselines, using the completed W1 CSV:

```bash
python run_extended_baseline_study.py ^
  --w1-csv results/results/postmerge_study/wu_citations/wu_graph.csv ^
  --prior-study-dir results/results/postmerge_study ^
  --output-dir results/extended_baselines ^
  --methods threshold,specter,lgbm ^
  --skip-existing
```

On Linux/macOS drop the `^` line breaks.

**Next experiment (not done with Llama 3.3):** attach the P1 judge to S2, U2, and SND.

```bash
ollama show llama3.3
python run_llm_on_baselines.py --output-dir results/llm_on_baselines_llama33
```

A 20-name Llama **3.2** attempt is in `results/llm_on_baselines_medium_llama32/` — the model accepted **0 / 2,734** pairs (all-NO). Treat that as a capacity failure, not a negative result for the method.

---

## What was left out of git (on purpose)

| Left out | Why |
|----------|-----|
| `v3/train_pub.json` | 169 MB; download script above |
| `DBLP-Citation-network-V18.*`, `dblp_data/` | 5–15 GB raw DBLP; not used for poster numbers |
| `handoff/` | Duplicate zips + extra copies of `train_pub.json` |
| SPECTER2 `*.npy` caches | 217 MB; regenerable |
| Root `whoiswho_*.csv`, `wu_clusters_*.csv` | Duplicates / 400 MB DBLP dumps |
| `research_paper.md` | Full text of the Nature paper; cite the DOI instead |

---

## Symposium files

`reu_symposium/` has the REU poster (48×36 PDF) and one-slide 16:9 preview. Title: **Selective Large Language Model Judgment for Author Name Disambiguation** (Ishfat Abrar Islam; faculty mentor Ken Christensen, USF).

---

## Citation notes for writeups

1. Chen et al. (2023). WhoIsWho benchmark, KDD. Dataset + SND.
2. Wu, Wang & Evans (2019). *Nature* 566:378–382. Graph-style AND we reimplemented.
3. Schulz et al. (2014). *EPJ Data Sci.* 3:11. Co-author + refs + co-citation graph.
4. Singh et al. (2023). SciRepEval / SPECTER2, EMNLP.
5. Grattafiori et al. (2024). Llama 3 herd of models. arXiv:2407.21783.
