# Benchmark report — split `val`

Generated: 2026-12-26T09:57:32

## Overall

| Model | N | Accuracy | Macro-F1 (95% CI) | Weighted-F1 | Predict time (s) |
| :--- | ---: | ---: | :--- | ---: | ---: |
| `m4_v2` | 116 | 0.862 | 0.862 [0.796, 0.923] | 0.863 | 22.24 |

## Macro-F1 by pairing profile

| Model | Consistent | Discrepant | Leniency_Bias | Strict_Bias | Late_Bloomer |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `m4_v2` | 0.846 (n=93) | 0.921 (n=23) | 0.841 (n=11) | 0.667 (n=8) | 0.667 (n=4) |

## Confusion matrices (rows = true, columns = predicted; order: End_No_Offer, Extend_Internship, Convert_Fulltime)

**m4_v2**

```
  40    6    0
   3   31    4
   0    3   29
```

