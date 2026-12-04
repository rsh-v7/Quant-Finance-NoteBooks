# Part A - White paper worked example

| Quantity | White paper | Replication | Difference |
|---|---|---|---|
| T1 (years) | 0.024660 | 0.024658 | -0.000002 |
| T2 (years) | 0.101370 | 0.101370 | -0.000000 |
| K0 near / next | 5100.000000 | 5100.000000 | 0.000000 |
| Put 3900 spline fit | 0.600000 | 0.603456 | 0.003456 |
| Put 4100 spline fit | 0.960000 | 0.964632 | 0.004632 |
| Put 4300 spline fit | 1.230000 | 1.228639 | -0.001361 |
| Sum dK/K^2 e^RT Q, near | 0.000916 | 0.000916 | -0.000000 |
| Sum dK/K^2 e^RT Q, next | 0.003600 | 0.003602 | 0.000002 |
| sigma^2 near | 0.072979 | 0.072962 | -0.000017 |
| sigma^2 next | 0.070942 | 0.070986 | 0.000044 |
| Weight on near month | 0.250000 | 0.250000 | 0.000000 |
| India VIX (full precision) | 26.660000 | 26.671015 | 0.011015 |
| sigma^2 near, rounded sum | 0.072979 | 0.072979 | 0.000000 |
| sigma^2 next, rounded sum | 0.070942 | 0.070942 | -0.000000 |
| India VIX (paper's rounding) | 26.660000 | 26.663536 | 0.003536 |

Call strikes dropped (outside knot range): [5700]

Sensitivity of India VIX (index points):
- R_-100bp: -0.0127
- R_+100bp: +0.0128
- no_spread_filter: +0.0040