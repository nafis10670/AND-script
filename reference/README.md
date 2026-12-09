# Reference results (student run on same na-v3 train data)

These CSVs are **optional baselines for comparison**. Your professor can reproduce them with `run_benchmark.py`.

| File | Method | Pairwise F1 (approx.) |
|------|--------|----------------------|
| `whoiswho_wu_cit_run.csv` | Wu graph + citation index | 0.6325 |
| `whoiswho_after_llm_smart_v2.csv` | Wu + LLM post-merge (smart v2, dual-signal) | 0.6977 |

Metrics are pairwise precision / recall / F1 over paper pairs within each atomic name, using ground truth from `train_author.json`.
