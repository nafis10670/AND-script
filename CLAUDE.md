# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

WhoIsWho na-v3 author name disambiguation (AND) study. Pipeline: Wu-style paper graph (W1), then a selective Llama 3.3 post-merge judge (P1). Headline metric: official per-name macro F1, train split, 160 names / 74,117 records. Full table: `README.md` and `results/results/extended_baselines/evaluation/summary_macro.md`. Detailed runbooks: `POSTMERGE_STUDY_README.md`, `EXTENDED_BASELINE_README.md`, `LLM_ON_BASELINES_README.md`, `PROFESSOR_README.md`.

## Commands

Flat repo of scripts run from the root. No build step and no linter config. Python 3.10+.

```bash
python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt

# Data: v3/train_pub.json (169 MB) is not in git. v3/whoiswho_citations.pkl is.
python download_whoiswho_data.py --out-dir v3
python run_benchmark.py --data-dir v3 --validate-only   # expect 160 atomic names, 73,835 papers

# Tests (unittest, synthetic data, no Ollama or v3 data needed)
python -m unittest test_extended_baselines
python -m unittest test_extended_baselines.ExtendedBaselineTests.test_candidate_and_merge   # single test

# Smoke run: 3 names, no LLM
python run_postmerge_study.py --data-dir v3 --output-dir results/postmerge_study_smoke --limit-names 3 --skip-llm

# Full matrix (many hours; P1 needs `ollama pull llama3.3`)
python run_postmerge_study.py --data-dir v3 --output-dir results/postmerge_study --skip-existing

# Extended baselines on the completed W1 CSV
python run_extended_baseline_study.py --w1-csv results/results/postmerge_study/wu_citations/wu_graph.csv \
  --prior-study-dir results/results/postmerge_study --output-dir results/extended_baselines \
  --methods threshold,specter,lgbm --skip-existing

# Next experiment: Llama 3.3 judge on S2/U2/SND
python run_llm_on_baselines.py --output-dir results/llm_on_baselines_llama33
```

- `test_mixed_script.py` and `test_then_run_replica.py` are not unit tests. They are Ollama diagnostic scripts for the legacy MuseScorer work.
- `run_llm_on_baselines.py` defaults to `--postmerge-dir results/postmerge_study` and `--extended-dir results/extended_baselines`, not the canonical `results/results/...` paths. Pass them explicitly when needed. `--dry-run-only` writes the manifest without LLM calls. `--backend openai` is the alternative to Ollama.
- Use `--skip-existing` on long runs. The runners resume from finished outputs.
- To rebuild citations, copy `.env.example` to `.env` (`OPENALEX_MAILTO`, optional `OPENALEX_API_KEY`).
- `results/results/` holds the canonical full-run CSVs and official evaluation. Write new runs to a new `results/<name>/` folder. Do not overwrite the canonical folder.

## Results facts (do not misquote)

- Macro F1: W1 0.596, R1 0.624, T1 0.648, P1 0.716, S2 0.733, U2 0.758, SND 0.885.
- W1, R1, T1 and P1 use the same gated candidate pairs. So P1's gain is judgment, not extra search.
- S2, U2 and SND are stronger *starting* clusterings. The Llama 3.3 judge has NOT been run on them yet (next experiment: `run_llm_on_baselines.py`).
- `results/results/postmerge_study/summary.md` is global micro F1 (W1 0.633, P1 0.719). Never quote it as the official score.
- `results/llm_on_baselines_medium_llama32/`: Llama 3.2 accepted 0 / 2,734 pairs (all-NO). It is a model-capacity failure, not a negative result. Llama 3.3 needs ~38.9 GB host memory in Ollama.
- W1 is our reimplementation of Wu, Wang & Evans (Nature 2019), not their code. Citations come from OpenAlex / Semantic Scholar (`v3/whoiswho_citations.pkl`), because `train_pub.json` has no reference lists.

## Code map (from the graphify graph)

- **Shared core:** `and_baseline_common.py` (candidate tables, name folds, `apply_pair_decisions`, `evaluate_dataframe`, `load_cluster_csv`, `save_json`). Imported by `baseline_pairwise_lgbm.py`, `baseline_specter_hac.py`, `baseline_threshold_merge.py`, `evaluate_extended_study.py`, `run_llm_on_baselines.py`, `test_extended_baselines.py`. A change here affects every baseline.
- **W1 graph:** `whoiswho_wu_disambiguator.py` (citations via `whoiswho_fetch_citations.py`, `fetch_semantic_scholar.py`). `wu_disambiguator.py` is the older DBLP version.
- **P1 judge:** `whoiswho_llm_postmerge.py`. Matrix runner: `run_postmerge_study.py` (W0/W1/R1/P0/P1/A1–A3). `run_llm_on_baselines.py` imports from `run_postmerge_study.py`.
- **Extended baselines:** `run_extended_baseline_study.py` calls `run()` in `baseline_threshold_merge.py` (T1), `baseline_specter_hac.py` (U2) and `baseline_pairwise_lgbm.py` (S1/S2). SND: `run_official_snd_baseline.py`. Stats / bootstrap CIs: `evaluate_extended_study.py`.
- **Name-wise folds:** tuned methods (T1, S1, S2) use deterministic name-wise folds. No name may be in both train and eval. Keep this leakage guard.
- **Legacy / earlier work:** `muse_scorer_*.py`, `replica*.py`, `mixed_*`, `phi4_analysis_report.txt` are the earlier MuseScorer/FAISS + Ollama (phi4, mistral) experiments on DBLP subsets. They are not part of the poster numbers.
- **Vendored code:** `WhoIsWho/` is the upstream WhoIsWho toolkit, plus BOND and MIND (ChatGLM/Llama/Qwen model files). Most god nodes in the graph (`ChatGLMConfig`, `*ModelForIND`) come from there. Do not edit it for study changes.
- **Known import cycle:** `WhoIsWho/whoiswho/dataset/__init__.py` ↔ `data_process.py`.
- **Poster:** `reu_symposium/` (poster PDF, one-slide preview, figures, `build_poster.py`).

## Graph gaps (as of 2026-12-11 build)

- Doc result nodes (for example "S2 LightGBM (F1 0.733)" in figures and READMEs) have no edge to the code that produces them. To go from a reported number to code, use the code map above, not `graphify path`.

## graphify

This project has a knowledge graph at graphify-out/ with god nodes, community structure, and cross-file relationships.

Rules:
- When graphify-out/graph.json exists, use the graph before your first grep, search or source-file read for a codebase question, and put this rule in every subagent prompt that explores code. For a precise structural lookup, run a terse `file:line` command — `graphify def NAME`, `graphify callers NAME` / `graphify callees NAME` (add `--depth 3` for callers of callers), `graphify chain FROM TO`, `graphify importers FILE`, `graphify tests NAME`, or `graphify outline FILE`; `callers` already cross-checks with rg, so do not grep again to confirm. Use `graphify query "<question>"` for a broad question about how a feature spans files. Read raw files only for the lines these commands point to. Use `graphify path "<A>" "<B>"` for relationships and `graphify explain "<concept>"` for focused concepts. When the answer is under a Markdown heading, `graphify section "<heading>"` prints that section's text, so the .md need not be opened. These return a scoped subgraph, usually much smaller than GRAPH_REPORT.md or raw grep output.
- If graphify-out/wiki/index.md exists, use it for broad navigation instead of raw source browsing.
- Read graphify-out/GRAPH_REPORT.md only for broad architecture review or when query/path/explain do not surface enough context.
- After modifying code, run `graphify update .` to keep the graph current (AST-only, no API cost).
- A committed graphify-out/graph.json is rewritten whole on every build, so a large diff to it in a pull request is expected. Do not flag it as churn or suggest skipping the graph rebuild or its hooks.
