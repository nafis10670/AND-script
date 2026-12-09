# Results layout

Canonical **full WhoIsWho na-v3** runs live under `results/` (this folder’s nested `results/` copy is the complete study).

| Path | What it is |
|------|------------|
| `results/postmerge_study/` | W0, W1, R1, P0, P1, A1–A3 paper-level CSVs. `summary.md` is **global micro** F1. |
| `results/extended_baselines/` | T1, U2, S1, S2, SND plus official **per-name macro** evaluation. |
| `results/extended_baselines/evaluation/summary_macro.md` | **Use this table** for papers and posters. |
| `llm_on_baselines_medium_llama32/` | 20-name attempt to put Llama 3.2 on R1/T1/U2/S1/S2/SND. Model was all-NO; not comparable to P1. |

SPECTER2 embedding caches are gitignored (`**/cache/`). Recompute with `run_extended_baseline_study.py` if you need them.

Older smoke tests (`*_smoke*`, `musescorer_whoiswho_test*`) are local-only and not in git.
