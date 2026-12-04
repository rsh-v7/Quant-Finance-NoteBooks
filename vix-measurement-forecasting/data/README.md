# Data

No data files are committed. Every series is free and is downloaded by the scripts themselves into `data_cache/` (ignored by git), so a fresh clone reproduces the results end to end. Raw NSE quotes are not redistributed here.

| Source | Series | Used in | Frequency, span | Access |
|---|---|---|---|---|
| NSE India VIX White Paper | Hypothetical NIFTY order book, near and next month | A | One snapshot | Typed into `part_a_whitepaper.py` from the paper |
| NSE live option chain | NIFTY best bid/ask, last price and open interest for every strike and expiry; NIFTY futures; official India VIX | B | Real time, market hours | [nseindia.com/option-chain](https://www.nseindia.com/option-chain) (JSON API) |
| NSE F&O bhavcopy | NIFTY option and futures close, settlement price, volume, open interest | C | Daily; UDiFF format from 8 Jul 2024, legacy format before | [nsearchives.nseindia.com](https://nsearchives.nseindia.com/) |
| NSE / Yahoo Finance | Official India VIX close (`^INDIAVIX`) | C, D | Daily, 2008 onwards | [NSE historical VIX](https://www.nseindia.com/reports-indices-historical-vix), Yahoo |
| Yahoo Finance | `^VIX` (open, high, low, close), `^GSPC`, `^NSEI`, US and world indices, 12 large US stocks, Treasury yield indices, US dollar index, VIXY ETF | D, E | Daily, 1990 onwards | [yfinance](https://github.com/ranaroussi/yfinance) |
| FRED (St. Louis Fed) | Treasury yields and spreads, Moody's Aaa/Baa, WTI oil, FX rates, Economic Policy Uncertainty, jobless claims, NFCI, unemployment, payrolls, CPI, PPI, industrial production, housing starts, consumer sentiment | E | Daily, weekly, monthly | [fred.stlouisfed.org](https://fred.stlouisfed.org/) public CSV (optional API key) |

## Avoiding look-ahead

A feature dated t must be known at the US close on day t:

- FRED daily series are lagged one business day.
- Weekly and monthly macro series are moved to their release dates. For example, initial claims for the week ending Saturday are published the following Thursday.

Data revisions are not handled.

## Manual fallbacks

| If this fails | Do this |
|---|---|
| Official India VIX history | Download it from [NSE's historical VIX page](https://www.nseindia.com/reports-indices-historical-vix) and save it as `data_cache/indiavix_manual.csv` (columns `Date, Close`). |
| A FRED series | Download the CSV from the series page and save it as `data_cache/fred/<SERIES_ID>.csv`, or set `FRED_API_KEY` as an environment variable. |
| NSE live option chain (401/403) | Use the manual CSV route described in the [project README](../README.md#reproducing). |
