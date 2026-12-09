# Author Disambiguation Benchmark — Professor Guide

Comparative pipeline on the **official WhoIsWho na-v3 train** split:

| Method | Script / entry point |
|--------|----------------------|
| 1. Wu graph baseline | `run_benchmark.py --method wu` |
| 2. Graph + LLM post-merge (smart v2) | `run_benchmark.py --method postmerge` |
| 3. MuseScorer improved (FAISS + LLM) | `run_benchmark.py --method musescorer` |

**Dataset (confirmed on AMiner CDN, June 2025):** **160 atomic names**, **73,835 papers**.

---

## What you receive

Your student sends **one or two zip files** (created with `prepare_handoff.py`):

| Zip | Contents | Size (approx.) |
|-----|----------|----------------|
| `author_disambiguation_benchmark_code_*.zip` | All Python scripts, `requirements.txt`, this README | ~1 MB |
| `author_disambiguation_benchmark_data_*.zip` | `v3/train_author.json`, `v3/train_pub.json` | ~170 MB |

If only the **code zip** is sent, download data with:

```bash
pip install requests
python download_whoiswho_data.py --out-dir v3
```

Official URLs (same source as [THUDM/WhoIsWho](https://github.com/THUDM/WhoIsWho)):

- https://lfs.aminer.cn/misc/ND-data/na-v3/train_author.json  
- https://lfs.aminer.cn/misc/ND-data/na-v3/train_pub.json  

---

## Setup (5 minutes)

**Requirements:** Python 3.10+, ~4 GB RAM, disk space for results and optional citation index.

1. Unzip code (and data) into a folder, e.g. `author_disambiguation_benchmark/`.
2. Create a virtual environment (recommended):

   ```bash
   python -m venv .venv
   # Windows
   .venv\Scripts\activate
   # Linux / macOS
   source .venv/bin/activate
   ```

3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Install and start **[Ollama](https://ollama.com/)** (for post-merge and MuseScorer):

   ```bash
   ollama pull mistral
   ```

5. Validate data:

   ```bash
   python run_benchmark.py --data-dir v3 --validate-only
   ```

   Expected output: `Data OK: 160 atomic names, 73,835 papers in train_pub.json`

---

## Quick smoke test (run this first)

Uses 3 atomic names only (~10–30 minutes depending on hardware):

```bash
python run_benchmark.py --data-dir v3 --output-dir results/smoke --model mistral --limit-names 3 --method all --fetch-citations
```

This runs all three methods and writes `results/smoke/mistral/metrics.json` and `metrics.md`.

---

## Full benchmark run

```bash
python run_benchmark.py --data-dir v3 --output-dir results/mistral --model mistral --method all --skip-existing
```

Compare multiple LLM backends (Wu graph runs once; post-merge and MuseScorer per model):

```bash
python run_benchmark.py --data-dir v3 --output-dir results --models mistral,phi4,llama3.1 --method all --skip-existing
```

Resume after interrupt:

```bash
python run_benchmark.py --data-dir v3 --output-dir results/mistral --model mistral --method postmerge,musescorer --resume --skip-existing
```

---

## Citation index (recommended for Wu baseline)

`train_pub.json` has no reference lists. For the citation-augmented Wu graph (closer to Wu et al.), build once:

```bash
python whoiswho_fetch_citations.py ^
  --train-author v3/train_author.json ^
  --train-pub v3/train_pub.json ^
  --out v3/whoiswho_citations.pkl
```

OpenAlex email and API key are **built into** `whoiswho_fetch_citations.py` — no env setup required. Or use `run_benchmark.py --fetch-citations`.

**Time:** ~2–3 hours for 73k papers at default rate limits.  
**Without the pkl:** Wu graph still runs using metadata only (coauthors, keywords, institution); scores will differ from citation-augmented runs.

For smoke tests only, pass `--fetch-citations` to `run_benchmark.py` (builds a small index automatically).

---

## Post-merge study (baselines + ablations)

**Start here:** [`POSTMERGE_STUDY_README.md`](POSTMERGE_STUDY_README.md) — full matrix, commands, outputs, and runtime for the professor handoff.

**Additional reviewer baselines:** [`EXTENDED_BASELINE_README.md`](EXTENDED_BASELINE_README.md)
adds official macro evaluation, score-threshold merging, SPECTER2+HAC, supervised
pairwise judges, and an official-code SND-all rerun.

Compares Wu alone, naive rule merge of the same gated pairs, and selective LLM judgment — plus dual-signal / model / pair-cap ablations. Writes `results/postmerge_study*/summary.md`.

Build a focused zip for this study only:

```bash
python prepare_handoff.py --postmerge-only --include-reference --out-dir handoff
```

| ID | Run |
|----|-----|
| W0 | Wu metadata-only |
| W1 | Wu + citations (`v3/whoiswho_citations.pkl`) |
| R1 | Rule merge on W1 (auto-YES on gated pairs, no LLM) |
| P1 | LLM on W1 (`llama3.3`, dual-signal, max 50) |
| P0 | LLM on W0 (same settings as P1) |
| A1 | Ablation: no `--require-dual-signal` |
| A2 | Ablation: `mistral` instead of `llama3.3` |
| A3 | Ablation: max pairs 20 |

**Smoke** (3 names; W0/W1/R1 need no Ollama; LLM arms need `ollama pull llama3.3` and `mistral`):

```bash
python run_postmerge_study.py --data-dir v3 --output-dir results/postmerge_study_smoke --limit-names 3
```

Wu + rule only (no Ollama):

```bash
python run_postmerge_study.py --data-dir v3 --output-dir results/postmerge_study_smoke --limit-names 3 --skip-llm
```

**Full 160-name run** (LLM arms take many hours; use `--skip-existing` to resume):

```bash
python run_postmerge_study.py --data-dir v3 --output-dir results/postmerge_study --skip-existing
```

Requires `v3/whoiswho_citations.pkl` for W1/R1/P1/A*. Without it, only W0 (+ optional P0) runs.

If `llama3.3` OOMs on your machine, smoke with a smaller main model (ablation still uses `mistral`):

```bash
python run_postmerge_study.py --data-dir v3 --output-dir results/postmerge_study_smoke --limit-names 3 --main-model llama3.2
```

---

## Data layout

```
v3/
  train_author.json          # ground truth: atomic_name -> author_id -> [paper_ids]
  train_pub.json             # paper metadata
  whoiswho_citations.pkl     # optional; build with whoiswho_fetch_citations.py
  whoiswho_musescorer.csv    # auto-generated by run_benchmark for MuseScorer
```

---

## Expected outputs

```
results/
  _shared/
    wu_graph.csv                 # Wu baseline (shared across models)
  mistral/
    wu_graph.csv
    postmerge_smart_v2.csv
    musescorer/
      <atomic_name>_improved_faiss_k15.csv
      musescorer_mistral_k15.ckpt.json
    metrics.json
    metrics.md
```

Re-run evaluation only:

```bash
python evaluate_benchmark.py --output-dir results/mistral --model mistral
```

---

## Runtime estimates (full na-v3, 160 names)

| Step | Approx. time |
|------|----------------|
| Citation fetch (OpenAlex) | 2–3 hours |
| Wu graph | 1–4 hours |
| Post-merge smart v2 | 3–8 hours per LLM model |
| MuseScorer `--all` | Days–weeks per LLM model |

Use `--skip-existing` to avoid redoing completed steps. On a cluster, split MuseScorer by atomic name:

```bash
python muse_scorer_improved.py --csv v3/whoiswho_musescorer.csv --all --llm mistral \
  --output-dir results/mistral/musescorer --name-from 0 --name-to 49 --resume
```

---

## Reference results (student baseline)

If the handoff zip includes `reference/`:

| File | Method | Pairwise F1 |
|------|--------|-------------|
| `reference/whoiswho_wu_cit_run.csv` | Wu + citations | 0.6325 |
| `reference/whoiswho_after_llm_smart_v2.csv` | Wu + LLM post-merge | 0.6977 |

These were produced on the same na-v3 train split (160 names). MuseScorer numbers depend on model and are written to `metrics.json` after a full run.

---

## Troubleshooting

| Issue | Fix |
|-------|-----|
| `Data OK` shows wrong counts | Re-download: `python download_whoiswho_data.py --out-dir v3` |
| Ollama connection error | Run `ollama serve` and `ollama pull mistral` |
| Wu runs without citations | Place `v3/whoiswho_citations.pkl` or use `--fetch-citations` |
| Out of memory (MuseScorer) | Use `--name-from` / `--name-to` to shard by atomic name |
| THUDM `LoadData()` 404 on Windows | Known bug (`os.path.join` in URLs); use `download_whoiswho_data.py` instead |

---

## Files in the code package

| File | Role |
|------|------|
| `run_benchmark.py` | Main orchestrator |
| `run_postmerge_study.py` | Post-merge baselines + ablations matrix |
| `whoiswho_wu_disambiguator.py` | Wu-style graph clustering |
| `whoiswho_llm_postmerge.py` | LLM post-merge (smart v2; `--accept-all` = rule merge) |
| `muse_scorer_improved.py` | FAISS + LLM disambiguation |
| `whoiswho_to_musescorer_csv.py` | JSON → MuseScorer CSV |
| `whoiswho_fetch_citations.py` | OpenAlex citation index |
| `evaluate_benchmark.py` | Pairwise P/R/F1 metrics |
| `download_whoiswho_data.py` | Dataset downloader |

Contact the student for questions about prior runs or environment details.
