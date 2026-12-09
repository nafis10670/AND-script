# Core AND baselines — full-run guide

This package adds reviewer-facing baselines to the completed W0/W1/R1/P0/P1/A1–A3 study:

- **T1:** interpretable score-threshold judge on exactly the R1/P1 candidate pairs
- **U2:** SPECTER2 title/keyword embeddings + agglomerative clustering
- **S1:** logistic-regression pair judge on the same candidate pairs
- **S2:** LightGBM pair judge on the same candidate pairs
- **SND:** official-code WhoIsWho SND-all, rerun train-only

All tuned methods use deterministic name-wise folds. No ambiguous name occurs in both
training and held-out evaluation. Final reports include global/micro pairwise metrics,
official per-name macro metrics, per-name rows, paired bootstrap confidence intervals,
and merge/candidate diagnostics.

## Inputs

Copy the professor's complete prior run into `results/postmerge_study/`. In particular:

```
results/postmerge_study/
  wu_citations/wu_graph.csv
  rule_merge/clusters.csv
  llm_llama33_dual_p50/postmerge.csv
  ...all other completed arms...
```

Do not use only `summary.json`: macro evaluation requires every paper-level CSV. The
runner rejects duplicate `(atomic_name, paper_id)` rows and the final evaluator should
only combine files with identical paper/name sets.

## Main environment

```bash
pip install -r requirements.txt
```

SPECTER2 downloads `allenai/specter2_base` and its proximity adapter on first use.
Embeddings are cached under the output directory.

## Smoke

```bash
python run_extended_baseline_study.py ^
  --w1-csv results/postmerge_study/wu_citations/wu_graph.csv ^
  --prior-study-dir results/postmerge_study ^
  --output-dir results/extended_baselines_smoke ^
  --methods threshold,specter,lgbm ^
  --limit-names 5
```

LightGBM needs enough names to contain positive and negative candidate pairs; use at
least 5–10 names if a 3-name smoke has only one label class.

## Full core run

```bash
python run_extended_baseline_study.py ^
  --w1-csv results/postmerge_study/wu_citations/wu_graph.csv ^
  --prior-study-dir results/postmerge_study ^
  --output-dir results/extended_baselines ^
  --methods threshold,specter,lgbm ^
  --skip-existing
```

Outputs:

```
results/extended_baselines/
  threshold_merge/clusters.csv
  specter2_hac/clusters.csv
  pairwise_logistic/clusters.csv
  pairwise_lgbm/clusters.csv
  cache/specter2_embeddings.npy
  evaluation/summary_macro.md
  evaluation/summary_micro.md
  evaluation/per_name_metrics.csv
  evaluation/significance.json
```

## Official-code SND-all

SND uses old dependencies and must be isolated from the main environment.

```bash
git clone https://github.com/THUDM/WhoIsWho.git WhoIsWho
python -m venv .venv-snd
.venv-snd\Scripts\activate
pip install -r WhoIsWho/requirements.txt

python run_official_snd_baseline.py --data-dir v3 --preflight
python run_official_snd_baseline.py ^
  --data-dir v3 ^
  --template-csv results/postmerge_study/wu_citations/wu_graph.csv ^
  --output-dir results/extended_baselines/official_snd
```

The adapter stages train data only, trains Word2Vec/paper embeddings only on train
papers, and preserves the official semantic + relational + DBSCAN + post-match
pipeline. Its row is called **SND-all official-code, train-only rerun**. Do not compare
it directly with the published 89.22 score, which uses the official full-v3 protocol.

After SND finishes, regenerate the combined evaluation:

```bash
python evaluate_extended_study.py ^
  --study-dir results/postmerge_study ^
  --out-dir results/extended_baselines/evaluation ^
  --method T1=results/extended_baselines/threshold_merge/clusters.csv ^
  --method U2=results/extended_baselines/specter2_hac/clusters.csv ^
  --method S1=results/extended_baselines/pairwise_logistic/clusters.csv ^
  --method S2=results/extended_baselines/pairwise_lgbm/clusters.csv ^
  --method SND=results/extended_baselines/official_snd/clusters.csv
```

## Return package

Return the complete `results/postmerge_study/` and `results/extended_baselines/`
directories. The CSVs—not screenshots or summary JSON alone—are required for final
macro evaluation, significance testing, and per-name error analysis.
