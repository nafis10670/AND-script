# LLM judgment on completed baselines

This package applies the same Llama 3.3 post-merge judge used for P1 to the
clusterings that are already finished:

- R1: rule merge on Wu + citations
- T1: score-threshold merge
- U2: SPECTER2 agglomerative clustering
- S1: logistic pairwise judge
- S2: LightGBM pairwise judge
- SND: official SND-all

For every starting clustering it also runs a matched accept-all rule control on
the same gated candidate pairs. That control shows whether any gain comes from
the LLM decision rather than from merging every flagged pair.

Do not rerun Wu, SPECTER2, LightGBM, logistic regression, or SND. This stage
only reads their existing paper-level CSVs.

## Required model

Use **llama3.3**, the same Ollama model as P1. A smaller fallback such as
llama3.2 can reject every candidate and leave the scores unchanged. Confirm
the model is installed and can answer one prompt before the full run:

```bash
ollama show llama3.3
ollama run llama3.3 "Reply with YES only."
```

## Required inputs

Place this code beside the completed result directories:

```text
results/postmerge_study/rule_merge/clusters.csv
results/extended_baselines/threshold_merge/clusters.csv
results/extended_baselines/specter2_hac/clusters.csv
results/extended_baselines/pairwise_logistic/clusters.csv
results/extended_baselines/pairwise_lgbm/clusters.csv
results/extended_baselines/official_snd/clusters.csv
```

Every file must contain the same papers and these columns: `atomic_name`,
`author_id`, `paper_id`, `cluster_id`, `coauthors`, `keywords`, and
`institution_norm`.

The existing environment used for P1 is sufficient. If starting fresh:

```bash
pip install pandas numpy tqdm ollama
```

## Check the workload first

```bash
python run_llm_on_baselines.py --dry-run-only
```

This writes `results/llm_on_baselines/run_manifest.json` and prints how many
LLM calls each method needs. It does not call the model.

## Full run

```bash
python run_llm_on_baselines.py --model llama3.3 --skip-existing
```

The run is resumable. If it stops, repeat the same command. Completed outputs
are skipped, and an unfinished LLM arm continues from its checkpoint. Do not
add `--fresh` unless you intend to discard that checkpoint.

Outputs:

```text
results/llm_on_baselines/
  run_manifest.json
  inputs/
  R1/rule/clusters.csv
  R1/llm/postmerge.csv
  T1/rule/clusters.csv
  T1/llm/postmerge.csv
  U2/rule/clusters.csv
  U2/llm/postmerge.csv
  S1/rule/clusters.csv
  S1/llm/postmerge.csv
  S2/rule/clusters.csv
  S2/llm/postmerge.csv
  SND/rule/clusters.csv
  SND/llm/postmerge.csv
  evaluation/summary_macro.md
  evaluation/summary_micro.md
  evaluation/per_name_metrics.csv
  evaluation/significance.json
```

`summary_macro.md` is the paper metric. In `significance.json`, compare each
`XL` row with its base `X` and its rule control `XR`. For example,
`U2L_minus_U2` is the LLM gain on SPECTER2, and `U2L_minus_U2R` is the LLM
versus blind merging.

## What to send back

Please return the complete `results/llm_on_baselines/` directory, including
every CSV and JSON file. Summary screenshots are not enough for the per-name
analysis.
