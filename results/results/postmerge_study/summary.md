# Post-merge study summary

| ID | Method | Records | P | R | F1 | Decisions / merges |
|----|--------|---------|---|---|-----|--------------------|
| W0 | Wu metadata-only | 74117 | 0.3851 | 0.7885 | 0.5175 | — |
| W1 | Wu + citations | 74117 | 0.7966 | 0.5245 | 0.6325 | — |
| R1 | Rule merge on W1 (dual, max50) | 74117 | 0.4579 | 0.7674 | 0.5736 | — |
| P0 | LLM on W0 (llama3.3, dual, max50) | 74117 | 0.3883 | 0.8569 | 0.5345 | — |
| P1 | LLM on W1 (llama3.3, dual, max50) | 74117 | 0.772 | 0.6736 | 0.7194 | — |
| A1 | Ablation no dual (llama3.3, max50) | 74117 | 0.7684 | 0.6779 | 0.7203 | — |
| A2 | Ablation model (mistral, dual, max50) | 74117 | 0.7672 | 0.639 | 0.6972 | — |
| A3 | Ablation pair cap (llama3.3, dual, max20) | 74117 | 0.7811 | 0.6159 | 0.6888 | — |
