# Medium-scale LLM cascade study

## Protocol

- Dataset subset: 20 deterministic names (seed 42), 8,836 paper-author records.
- Starting methods: R1, T1, U2, S1, S2, and SND.
- Judge: local `llama3.2`, dual-signal candidate gating, at most 50 pairs per name.
- Controls: an accept-all rule pass over the identical gated pairs.
- Total LLM decisions: 2,734.

The intended `llama3.3` model could not be run on this computer because Ollama
could not allocate the approximately 38.9 GB host buffer needed to load it.
These results are therefore a model-fallback experiment and are not directly
comparable to the earlier P1 result produced by Llama 3.3.

## Official macro results

| Base | Base F1 | Base + Llama 3.2 | Change | Base + accept-all rule |
|---|---:|---:|---:|---:|
| R1 | 0.6183 | 0.6183 | 0.0000 | 0.5695 |
| T1 | 0.5612 | 0.5612 | 0.0000 | 0.6263 |
| U2 | 0.7727 | 0.7727 | 0.0000 | 0.5284 |
| S1 | 0.6910 | 0.6910 | 0.0000 | 0.5806 |
| S2 | 0.7029 | 0.7029 | 0.0000 | 0.5802 |
| SND | 0.8616 | 0.8616 | 0.0000 | 0.5285 |

## Interpretation

Llama 3.2 accepted zero of the 2,734 candidate pairs, so every LLM output is
identical to its input. A manual check of a candidate pair whose two clusters
share a gold author also returned `NO`. This is degenerate all-NO behavior, not
evidence that post-merging cannot improve these baselines.

Blindly accepting every gated pair is generally unsafe. It significantly hurt
R1, U2, S1, S2, and SND by increasing recall at the cost of much lower
precision. T1 was the only base where accept-all improved mean macro F1
(+0.0651), but its 20-name confidence interval crossed zero.

The experiment runner and evaluation path are validated, but the paper-facing
experiment should use the same Llama 3.3 judge as P1 on hardware that can load
that model. The 20-name Llama 3.2 results should be reported only as a model
capacity/compatibility failure.
