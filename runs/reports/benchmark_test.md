# Benchmark report — split `test`

Generated: 2026-12-26T01:56:10

## Overall

| Model | N | Accuracy | Macro-F1 (95% CI) | Weighted-F1 | Predict time (s) |
| :--- | ---: | ---: | :--- | ---: | ---: |
| `m1` | 221 | 0.814 | 0.808 [0.751, 0.858] | 0.806 | 0.04 |
| `m2` | 221 | 0.814 | 0.817 [0.766, 0.864] | 0.815 | 81.73 |
| `m3` | 221 | 0.742 | 0.745 [0.689, 0.801] | 0.742 | 0.00 |
| `m3_tuned` | 221 | 0.719 | 0.725 [0.672, 0.782] | 0.723 | 0.00 |

## Macro-F1 by pairing profile

| Model | Consistent | Discrepant | Leniency_Bias | Strict_Bias | Late_Bloomer |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `m1` | 0.830 (n=182) | 0.642 (n=39) | 0.581 (n=16) | 0.667 (n=8) | 0.190 (n=15) |
| `m2` | 0.819 (n=182) | 0.757 (n=39) | 0.663 (n=16) | 0.667 (n=8) | 0.356 (n=15) |
| `m3` | 0.759 (n=182) | 0.622 (n=39) | 0.523 (n=16) | 0.636 (n=8) | 0.354 (n=15) |
| `m3_tuned` | 0.717 (n=182) | 0.708 (n=39) | 0.719 (n=16) | 0.667 (n=8) | 0.232 (n=15) |

## Confusion matrices (rows = true, columns = predicted; order: End_No_Offer, Extend_Internship, Convert_Fulltime)

**m1**

```
  72    5    0
  18   45   13
   0    5   63
```

**m2**

```
  63   14    0
   9   57   10
   0    8   60
```

**m3**

```
  54   21    2
  12   51   13
   0    9   59
```

**m3_tuned**

```
  52   24    1
  11   52   13
   0   13   55
```

