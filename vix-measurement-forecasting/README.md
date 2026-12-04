# Measuring and Forecasting Volatility

**Rebuilding India VIX from NSE's own data, measuring the variance risk premium, and testing whether next-day VIX moves can be predicted with machine learning.**

![Official vs replicated India VIX, May–November 2026](images/india_vix_daily_replication.png)

A replication of two working papers with real, free market data:

- NSE's **India VIX White Paper**, which explains how India VIX is computed.
- **Bai & Cai (2025)**, *Predicting VIX with adaptive machine learning*, which asks whether the next VIX move can be forecast.

Variance swaps and the variance risk premium supply the theory that connects them.

The project was written for ECON F413 Financial Engineering at BITS Pilani (2026–27). The full write-up is in [`report/Measuring_and_Forecasting_Volatility.pdf`](report/Measuring_and_Forecasting_Volatility.pdf).

## Questions

1. Does an implementation of the India VIX white paper reproduce its worked example? Does it track the official index on real data, both from end-of-day files and live from the order book?
2. How large is the variance risk premium (implied minus subsequently realised variance) in the US and in India?
3. Can Bai & Cai's adaptive machine-learning framework be rebuilt from free data? Does its accuracy survive after 2020, the end of the paper's sample, and does it pay when traded?

## Key findings

- **The white-paper example is reproduced exactly:** India VIX = 26.66, with every intermediate number matching.
- **India VIX can be rebuilt from public NSE files.** Rebuilt daily from bhavcopies, it tracks the official close with a mean absolute error of **0.13 points** (May–Nov 2026, correlation 0.996). Through the March 2020 crash (peak 83.6) the error is **0.30 points**.
- **Live from the order book it stays within 0.10–0.17 points.** On 1 December 2026, 15 snapshots were computed from NSE's best bid/ask quotes with the white paper's 30% spread filter applied literally.
- **Fear is overpriced on average.** Implied volatility exceeded the volatility realised over the next month by **4.1 points in the US** (1990–2026) and **2.9 points in India** (2008–2026). Selling one-month variance swaps made money in 84% / 78% of months, but one month of 2020 erased about 11 years of India's premium.
- **Next-day VIX direction is predictable, but hard to monetise.** Over 2010–2020 the decision tree is right **57.5%** of the time (paper: 58.2%) and AdaBoost **57.0%** (56.9%). The tree models stay at 58–59% in 2021–2026, significantly better than a HAR benchmark. AdaBoost's long/short strategy on the VIX index has a Sharpe ratio of 1.80 (paper: 1.73). On VIXY, a fund that can actually be traded, the Sharpe ratio falls to about 0.5 and is not significant.

## Method

### India VIX (Parts A–C)

For each of the near and next monthly expiries, the variance is computed from a strip of out-of-the-money NIFTY options:

$$\sigma^2=\frac{2}{T}\sum_i\frac{\Delta K_i}{K_i^2}\,e^{RT}\,Q(K_i)-\frac{1}{T}\left(\frac{F}{K_0}-1\right)^2$$

The two variances are then interpolated to a constant 30 days, with time counted in minutes:

$$\text{India VIX}=100\sqrt{\left[T_1\sigma_1^2\,\frac{N_{T_2}-N_{30}}{N_{T_2}-N_{T_1}}+T_2\sigma_2^2\,\frac{N_{30}-N_{T_1}}{N_{T_2}-N_{T_1}}\right]\frac{N_{365}}{N_{30}}}$$

The white paper's own choices are kept:

- **Expiries:** monthly expiries only, rolling to the next pair when 3 or fewer trading days remain.
- **Forward and K0:** the forward is the NIFTY futures price (from put-call parity when futures quotes are unavailable). K0 is the first strike below the forward.
- **Bad quotes:** a quote is rejected if (ask − bid)/mid > 30%. Rejected quotes are re-priced with a natural cubic spline through the remaining quotes, and strikes outside the spline's range are dropped.

| Part | What | Data |
|---|---|---|
| A | The white paper's worked example, step by step | Order book printed in the paper |
| B | Live India VIX from the order book, the white paper's exact method | NSE option chain (best bid/ask) |
| C | Daily India VIX from end-of-day files, May–Nov 2026 and Feb–Apr 2020 | NSE F&O bhavcopy, official India VIX |

**End-of-day data has no bid/ask quotes.** Bhavcopies carry closing and settlement prices instead, so in Part C the 30% spread filter becomes "the contract traded that day". Untraded strikes are filled with the same spline. As a robustness check, the index is also rebuilt from settlement prices.

![Contribution of each strike in the white-paper example](images/whitepaper_strike_contributions.png)

### Variance risk premium (Part D)

The variance risk premium is implied variance (VIX², India VIX²) minus the variance realised over the next 21 trading days. Realised variance is (252/21) × the sum of the 21 squared daily log returns.

A short one-month variance swap is sold every 21 trading days. Variance notional is set to vega notional / (2K), so the P&L is in volatility points. Positions do not overlap, so no day counts towards two of them. A Newey-West regression tests whether implied variance is an unbiased forecast of realised variance.

### Adaptive machine learning (Part E), following Bai & Cai (2025)

- **Target:** whether VIX closes higher tomorrow than today.
- **Features:** 204 free proxies from Yahoo Finance and FRED for the paper's 278 Bloomberg variables. They cover VIX and S&P 500 technicals, world indices, large stocks, bonds and credit, FX, oil, macro releases and calendar effects. Macro series are moved to their release dates to avoid look-ahead.
- **Models:** naive Bayes, logistic regression, decision tree, random forest, AdaBoost and a neural network (MLP), plus a soft-vote ensemble. A HAR model is the benchmark.
- **Adaptive loop:**
  - Each model trains on a rolling window of 3,600 trading days with blocked 5-fold cross-validation, and with up and down days balanced in every training set.
  - It is retrained when its error rate over the last 120 days exceeds 42.5%, but only after at least 120 days in production.
  - The test period runs from 4 January 2010 to 27 November 2026 (4,255 days).
- **Evaluation:**
  - Accuracy, with Harvey-Leybourne-Newbold (HLN) tests against HAR.
  - The paper's long/short strategy on the VIX index.
  - A check on the VIXY fund, which can actually be traded, net of 5 bp costs.

## Results

**Daily India VIX from NSE bhavcopies.** Errors are in index points.

| Window and specification | Days | MAE | RMSE | Corr. (levels) | Within 0.5 pts |
|---|---|---|---|---|---|
| 2026, close prices (main) | 143 | 0.13 | 0.25 | 0.996 | 96.5% |
| 2026, settlement prices | 143 | 0.34 | 0.47 | 0.982 | 79.0% |
| 2020 crash, close prices (main) | 57 | 0.30 | 0.59 | 1.000 | 87.7% |
| 2020 crash, settlement prices | 58 | 4.68 | 7.01 | 0.958 | 25.9% |

The largest errors fall on the three roll days when both expiries are more than 30 days away. Excluding them, the 2026 MAE is 0.10 points.

![India VIX through the 2020 crash](images/india_vix_2020_crash.png)

**Live from the order book, 1 December 2026, 12:39–12:57 IST.** The replicated value moved with the official one, with a steady gap of −0.14 points on average. In the final snapshot it read 15.85 against the official 16.00.

![Live India VIX snapshots](images/india_vix_live_snapshots.png)

**Variance risk premium.**

| | US: VIX vs S&P 500 | India: India VIX vs NIFTY 50 |
|---|---|---|
| Sample | 1990–2026 | 2008–2026 |
| Mean implied / realised vol | 19.4 / 15.3 | 19.7 / 16.8 |
| Mean VRP, vol points | 4.1 | 2.9 |
| Days with positive VRP | 85.8% | 79.3% |
| Short variance swap: months with a profit | 84.2% | 77.9% |
| Worst month, vol points | −88.9 (Mar 2020) | −174.9 (Feb 2020) |

![Short variance swap P&L](images/short_variance_swap_pnl.png)

**Next-day VIX direction.** Correct ratio by model; the HLN statistic is shown with its p-value in brackets. Naive Bayes and the MLP are in the report's full table.

| Model | Bai & Cai 2010–20 | Ours 2010–20 | HLN vs HAR | Ours 2021–26 | HLN vs HAR |
|---|---|---|---|---|---|
| Decision tree | 58.2% | 57.5% | 4.08 (0.000) | 59.4% | 2.57 (0.010) |
| AdaBoost | 56.9% | 57.0% | 4.14 (0.000) | 58.5% | 2.22 (0.027) |
| Logistic regression | 55.2% | 56.6% | 3.88 (0.000) | 56.3% | 0.73 (0.464) |
| Random forest | 56.0% | 56.5% | 4.43 (0.000) | 58.3% | 2.34 (0.019) |
| Ensemble | 56.6% | 54.4% | 2.59 (0.010) | 53.9% | −1.00 (0.319) |
| HAR (benchmark) | 52.5% | 52.3% | — | 55.1% | — |

![Accuracy by model](images/ml_accuracy_by_model.png)

**From forecast to trade.** On the VIX index, AdaBoost's long/short strategy earns 0.94% a day (paper: 0.90%). Even HAR earns 0.56% a day, because daily VIX changes mean-revert strongly. The VIX index cannot be bought, though. On VIXY the same signals earn about a fifth to a sixth as much, and no t-statistic for 2011–2020 reaches 1.96. Most of the predictability is mean reversion plus a Friday-to-Monday effect, and VIX futures already price it.

![Strategy returns on the VIX index](images/ml_vix_strategy.png)

## Limitations

- **Data substitutes.** The paper's 278 Bloomberg variables are replaced by free proxies, and its put/call volume and open-interest group is missing. Bhavcopy closing prices stand in for bid/ask, and a flat rate stands in for MIBOR. India VIX moves by only about ±0.013 points per ±100 bp change in the rate.
- **Some design choices are not specified by the paper.** It does not fix the window for the retraining trigger, the hyper-parameter grids or how the ensemble is built. The report states the choices made here. The reported run used reduced grids (`--fast`) to fit the computing budget.
- **The roll date is ambiguous.** "3 trading days left" admits more than one reading, and the largest India VIX errors fall on roll days.
- **There is one out-of-sample path.** 2021–2026 is a single realisation, and accuracy differences of 1–2 points between models are within sampling noise.
- **Macro data revisions are not handled,** which is a mild source of look-ahead.

## Reproducing

```bash
cd vix-measurement-forecasting
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python run_all.py --fast      # Parts A, C, D, E; E with small grids (as in the report)
python run_all.py             # same, with the full hyper-parameter grids (about 1 hour)
python run_all.py --only A,D  # a subset
```

Results are written to `outputs/` and zipped to `outputs.zip`. Downloads are cached in `data_cache/`, so re-runs are fast. Neither folder is committed. The outputs of the run reported in the PDF are frozen in [`results/`](results/).

| Part | Script | Data | Internet | Typical time |
|---|---|---|---|---|
| A | `part_a_whitepaper.py` | White-paper order book | no | seconds |
| B | `part_b_live_snapshot.py` | NSE live option chain | yes, during market hours | 1 min per snapshot |
| C | `part_c_bhavcopy_history.py` | NSE F&O bhavcopy + official India VIX | yes | 5–15 min |
| D | `part_d_vrp.py` | Yahoo: ^VIX, ^GSPC, ^INDIAVIX, ^NSEI | yes | < 1 min |
| E | `part_e_ml_bai_cai.py` | Yahoo + FRED (about 200 features) | yes | `--fast` 10–25 min |

**Live snapshots (Part B)** must run during NSE market hours (09:15–15:30 IST):

```bash
python part_b_live_snapshot.py --loop 15 --every 60    # 15 snapshots, one a minute
```

NSE sometimes refuses scripted requests and returns 401 or 403. If that happens:

1. Download the NIFTY option chain CSVs for the near-month and next-month **monthly** expiries from [nseindia.com/option-chain](https://www.nseindia.com/option-chain).
2. Note the official India VIX shown at that moment.
3. Run:

```bash
python part_b_live_snapshot.py --csv-near near.csv --csv-next next.csv \
   --near-expiry 2026-12-29 --next-expiry 2027-01-25 --official 16.00 --time "2026-12-01 12:57"
```

**FRED access.** If `fred.stlouisfed.org` times out on your network, set a free [FRED API key](https://fredaccount.stlouisfed.org/apikey) as an environment variable (`export FRED_API_KEY=...`). Do not paste it into `config.py` in a committed copy.

**Settings** are all in [`config.py`](config.py):

- the risk-free rate, the roll rule and the spread cut-off;
- the bhavcopy windows;
- the ML windows, the retraining trigger and the trading cost.

**Troubleshooting:**

- **NSE downloads fail:** run the script again; files already downloaded are cached. If the official India VIX history cannot be fetched, save it from [NSE's historical VIX page](https://www.nseindia.com/reports-indices-historical-vix) as `data_cache/indiavix_manual.csv`.
- **Yahoo rate limits:** wait a minute and run again.
- **A part fails:** `run_all.py` carries on with the other parts and records the failure in `outputs/results_summary.md`.

## Repository layout

```
vix-measurement-forecasting/
├── README.md
├── report/                      full write-up (PDF)
├── run_all.py                   runs every part, collects results_summary.md
├── config.py                    all settings
├── part_a_whitepaper.py         white-paper worked example
├── part_b_live_snapshot.py      live India VIX from the NSE order book
├── part_c_bhavcopy_history.py   daily India VIX from NSE bhavcopies
├── part_d_vrp.py                variance risk premium, US and India
├── part_e_ml_bai_cai.py         Bai & Cai adaptive ML replication
├── vixlib/                      shared code
│   ├── indiavix.py              India VIX method: spread filter, spline, variance, interpolation
│   ├── nse.py                   NSE option chain, bhavcopy and India VIX downloads
│   ├── market.py                Yahoo Finance and FRED downloads with caching
│   ├── features.py              feature construction for the ML models
│   └── common.py                output folders, plot style, HTTP session
├── results/                     frozen outputs of the reported run (tables and summaries)
├── images/                      charts used in this README
├── data/                        data sources (downloads are not committed)
└── requirements.txt
```

## References

- National Stock Exchange of India. *India VIX White Paper*. NSE Indices Ltd.
- Bai, Y. and Cai, C. X. (2025). Predicting VIX with adaptive machine learning. *Quantitative Finance*. doi:10.1080/14697688.2024.2439458
- CBOE (2019). *VIX White Paper: CBOE Volatility Index*.
- Corsi, F. (2009). A simple approximate long-memory model of realized volatility. *Journal of Financial Econometrics*, 7, 174–196.
- Harvey, D., Leybourne, S. and Newbold, P. (1997). Testing the equality of prediction mean squared errors. *International Journal of Forecasting*, 13, 281–291.
- Bergmeir, C., Hyndman, R. J. and Koo, B. (2018). A note on the validity of cross-validation for evaluating autoregressive time series prediction. *Computational Statistics & Data Analysis*, 120, 70–83.

## AI use

As permitted for the assignment, an AI assistant (Anthropic's Claude) was used to write the replication code and to draft the report. I read both working papers myself, and I first worked through the white-paper India VIX calculation by hand on paper before checking it against the code. I ran all code on my own machine against live data sources and checked the outputs and their interpretation.
