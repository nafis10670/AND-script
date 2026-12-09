# Post-merge study summary

| ID | Method | Records | P | R | F1 | Decisions / merges |
|----|--------|---------|---|---|-----|--------------------|
| W0 | Wu metadata-only | 1157 | 0.9149 | 0.6844 | 0.783 | — |
| W1 | Wu + citations | 1157 | 0.9987 | 0.5543 | 0.713 | — |
| R1 | Rule merge on W1 (dual, max50) | 1157 | 0.8357 | 0.6972 | 0.7602 | 122 / 90 |
| P0 | LLM on W0 (llama3.2, dual, max50) | 1157 | 0.9149 | 0.6844 | 0.783 | 113 |
| P1 | LLM on W1 (llama3.2, dual, max50) | 1157 | 0.9987 | 0.5543 | 0.713 | 122 |
| A1 | Ablation no dual (llama3.2, max50) | 1157 | 0.9987 | 0.5543 | 0.713 | 150 |
| A2 | Ablation model (mistral, dual, max50) | 1157 | 0.9981 | 0.6541 | 0.7903 | 122 |
| A3 | Ablation pair cap (llama3.2, dual, max20) | 1157 | 0.9987 | 0.5543 | 0.713 | 60 |
