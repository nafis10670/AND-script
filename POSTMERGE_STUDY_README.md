# Post-merge study — Professor guide

**Dataset:** WhoIsWho na-v3 train — 160 atomic names, 73,835 papers.

For the reviewer-ready classical baselines and official macro evaluation, continue
with [`EXTENDED_BASELINE_README.md`](EXTENDED_BASELINE_README.md) after completing
this post-merge matrix. Please return the complete result directories, not only
`summary.json`.

**Research question:** Does adding an LLM as a *judgment* step after graph clustering outperform both the graph alone and a naive rule that merges the same candidate pairs?

The rule-merge baseline (R1) uses **identical** candidate gating as the LLM runs — so any gain in P1 over R1 comes from **judgment**, not from finding different pairs.

---

## Experiment matrix

| ID | What it does |
|----|----------------|
| **W0** | Wu graph, metadata only (no citations, no LLM) |
| **W1** | Wu graph + citation links (`v3/whoiswho_citations.pkl`) |
| **R1** | Rule merge on W1: auto-merge all gated candidate pairs (no LLM) |
| **P1** | LLM on W1: merge only when model says YES (`llama3.3`, dual-signal, max 50 pairs/name) |
| **P0** | Same LLM settings as P1, but starting from W0 |
| **A1** | Ablation: no dual-signal gating (looser candidates) |
| **A2** | Ablation: `mistral` instead of `llama3.3` |
| **A3** | Ablation: max 20 pairs per name instead of 50 |

Entry point: `run_postmerge_study.py`

---

## Setup

**Requirements:** Python 3.10+, ~4 GB RAM, Ollama for LLM arms.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate

pip install -r requirements.txt
```

**Ollama** (for P0, P1, A1, A2, A3 only — W0/W1/R1 need no LLM):

```bash
ollama pull llama3.3
ollama pull mistral
```

Unzip the **data** zip so you have:

```
v3/
  train_author.json
  train_pub.json
  whoiswho_citations.pkl
```

If `whoiswho_citations.pkl` is missing, build it (~2–3 hours):

```bash
python whoiswho_fetch_citations.py ^
  --train-author v3/train_author.json ^
  --train-pub v3/train_pub.json ^
  --out v3/whoiswho_citations.pkl
```

---

## Commands (run in order)

### 1. Smoke test (3 names, ~30–60 min with LLM)

```bash
python run_postmerge_study.py --data-dir v3 --output-dir results/postmerge_study_smoke --limit-names 3
```

Wu + rule only (no Ollama):

```bash
python run_postmerge_study.py --data-dir v3 --output-dir results/postmerge_study_smoke --limit-names 3 --skip-llm
```

Compare your smoke `summary.md` to `reference/postmerge_study_smoke/summary.md` (included if you used `--include-reference` when building the zip). Row counts and F1 should be in the same ballpark; exact LLM numbers depend on hardware and model.

### 2. Full run (160 names, many hours; resumable)

```bash
python run_postmerge_study.py --data-dir v3 --output-dir results/postmerge_study --skip-existing
```

Use `--skip-existing` to resume after interrupt without redoing completed arms.

---

## Expected outputs

```
results/postmerge_study/
  wu_metadata/wu_graph.csv
  wu_citations/wu_graph.csv
  rule_merge/clusters.csv
  llm_llama33_dual_p50/postmerge.csv      # P1
  llm_on_metadata/postmerge.csv           # P0
  abl_no_dual/postmerge.csv               # A1
  abl_mistral_dual_p50/postmerge.csv      # A2
  abl_llama33_dual_p20/postmerge.csv      # A3
  summary.md
  summary.json
```

Read **`summary.md`** for the final comparison table (pairwise P, R, F1).

---

## Runtime estimates (full 160 names)

| Step | Approx. time |
|------|----------------|
| W0 + W1 + R1 | 1–4 hours total |
| Each LLM arm (P0, P1, A1, A2, A3) | 3–8 hours each |
| **Full matrix** | ~1–2 days depending on GPU/CPU |

W0, W1, and R1 do not call Ollama.

---

## Success criteria

- **W0 ≠ W1** when citation pkl is present (citation arm is active).
- **R1 and P1** use the same gated candidate pairs; **P1 F1 > R1 F1** supports the claim that selective LLM judgment beats naive auto-merge.
- A1/A2/A3 appear as separate rows in `summary.md`.

---

## Troubleshooting

| Issue | Fix |
|-------|-----|
| `llama3.3` OOM | `python run_postmerge_study.py ... --main-model llama3.2` |
| Ollama connection error | Run `ollama serve`; confirm `ollama pull llama3.3` |
| W1/R1/P1 skipped | Place `v3/whoiswho_citations.pkl` in data folder |
| Interrupted run | Re-run with `--skip-existing` |

---

## Smoke reference (3 names, student machine)

Included under `reference/postmerge_study_smoke/` when the handoff zip was built with `--include-reference`. Smoke used `llama3.2` as main model on one machine where `llama3.3` OOM'd; full run should use `llama3.3` per default.

| ID | F1 (smoke) |
|----|------------|
| W0 | 0.783 |
| W1 | 0.713 |
| R1 | 0.760 |
| P1 | 0.713 |
| A2 (mistral) | 0.790 |

See `reference/postmerge_study_smoke/summary.md` for the full table.
