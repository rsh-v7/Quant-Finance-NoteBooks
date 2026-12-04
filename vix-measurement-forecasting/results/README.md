# Results of the reported run

These are the outputs behind every number in the [report](../report/Measuring_and_Forecasting_Volatility.pdf):

- **Historical data:** runs to 27 November 2026.
- **Live snapshots:** taken on 1 December 2026.
- **Part E:** run with `--fast`.

A fresh run writes to `outputs/` instead and leaves this folder untouched. Figures are not duplicated here; the README charts are in [`../images/`](../images/), and a run regenerates all of them.

| File | Contents |
|---|---|
| `results_summary.md` | Every part's summary in one file. Its status table at the top lists only the last `run_all.py` call (Part E). |
| `results.json` | Headline numbers from all parts, machine-readable |
| **Part A: white-paper example** | |
| `part_a/summary.md`, `summary.csv` | Published against replicated value for every intermediate quantity |
| `part_a/near_month_table.csv`, `next_month_table.csv` | Strike by strike: mid quotes, spreads, the 30% test, Q(K), ΔK and contribution |
| `part_a/spline_coefficients.csv` | Natural cubic spline coefficients a, b, c, d for the put quotes |
| **Part B: live order book** | |
| `part_b/live_log.csv` | 15 snapshots, each with forwards, K0, per-expiry variances, re-priced quote counts, and replicated and official India VIX |
| `part_b/summary.md` | Summary of the snapshots |
| **Part C: daily rebuild** | |
| `part_c/daily_replication.csv` | Daily rebuild (close and settlement versions) against the official close, 2026 and 2020 |
| `part_c/stats.csv`, `summary.md` | Error statistics by window and specification |
| **Part D: variance risk premium** | |
| `part_d/vrp_stats.csv`, `summary.md` | Variance risk premium and short variance swap statistics, US and India |
| **Part E: machine learning** | |
| `part_e/metrics.csv` | Accuracy, information coefficient, timing ratio, HLN tests, retrain counts and spike accuracy, by model and period |
| `part_e/metrics_by_year.csv` | Correct ratio by model and year |
| `part_e/strategy.csv` | Long/short strategy statistics on the VIX index and on VIXY |
| `part_e/predictions.csv` | Daily out-of-sample predictions and probabilities for every model, 2010–2026 |
| `part_e/retrains.csv` | Every retraining event: trigger error, training window, chosen hyper-parameters |
| `part_e/validation.csv` | Model selection on the 2008–09 validation block |
| `part_e/feature_importance.csv` | Feature importance (AdaBoost, random forest, decision tree) with variable group |
| `part_e/next_day_signal.csv` | Each model's call for the next trading day after the last close in the sample |
| `part_e/summary.md` | Summary of Part E |

Raw NSE option-chain snapshots from Part B are not included.
