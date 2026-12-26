# Benchmark report — split `val`

Generated: 2026-12-26T14:59:42

## Overall

| Model | N | Accuracy | Macro-F1 (95% CI) | Weighted-F1 | Predict time (s) |
| :--- | ---: | ---: | :--- | ---: | ---: |
| `m4_v1` | 116 | 0.845 | 0.846 [0.782, 0.907] | 0.846 | 0.00 |

## Macro-F1 by pairing profile

| Model | Consistent | Discrepant | Leniency_Bias | Strict_Bias | Late_Bloomer |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `m4_v1` | 0.836 (n=93) | 0.882 (n=23) | 0.841 (n=11) | 0.667 (n=8) | 0.489 (n=4) |

## Confusion matrices (rows = true, columns = predicted; order: End_No_Offer, Extend_Internship, Convert_Fulltime)

**m4_v1**

```
  40    6    0
   5   30    3
   0    4   28
```

