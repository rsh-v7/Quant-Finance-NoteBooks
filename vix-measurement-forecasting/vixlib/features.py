"""Feature set for the Bai & Cai (2025) replication, built only from free data.

Bai & Cai use 278 Bloomberg variables in 14 groups. We rebuild each group with free proxies
(Yahoo Finance + FRED). Every feature in row t is known at the US close of day t:
  * FRED daily series are lagged one business day (published the next morning),
  * weekly / monthly macro series are shifted to their *release* date (approximate lags below),
  * DXY (settles ~1h after the equity close) is lagged one day.
Feature names carry a group prefix (e.g. 'vix__', 'macro__') used for importance by group.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .market import yahoo, fred

YAHOO_INDICES = {"^GSPC": "SPX", "^DJI": "DJI", "^IXIC": "NASDAQ", "^RUT": "RUSSELL2000"}
YAHOO_WORLD = {"^FTSE": "FTSE", "^GDAXI": "DAX", "^N225": "NIKKEI", "^HSI": "HANGSENG", "^GSPTSE": "TSX"}
YAHOO_EQUITIES = {"IBM": "IBM", "AAPL": "AAPL", "MSFT": "MSFT", "GE": "GE", "BMY": "BMY", "FDX": "FDX",
                  "JPM": "JPM", "XOM": "XOM", "INTC": "INTC", "KO": "KO", "WMT": "WMT", "PG": "PG"}
YAHOO_YIELDS = {"^IRX": "UST3M", "^FVX": "UST5Y", "^TNX": "UST10Y", "^TYX": "UST30Y"}
YAHOO_FX = {"DX-Y.NYB": "DXY"}
FRED_DAILY = ["DGS2", "DGS10", "DTB3", "T10Y2Y", "T10Y3M", "DAAA", "DBAA", "DCOILWTICO",
              "DEXJPUS", "DEXUSUK", "DEXSZUS", "DEXCAUS", "USEPUINDXD"]
# series id -> days from observation date to public release (approximate, conservative)
FRED_WEEKLY = {"ICSA": 5, "CCSA": 12, "NFCI": 5}
FRED_MONTHLY = {"UNRATE": 40, "PAYEMS": 40, "CPIAUCSL": 50, "INDPRO": 50, "UMCSENT": 45,
                "PPIACO": 45, "HOUST": 50}


def _asof(s: pd.Series, idx: pd.DatetimeIndex, lag_days: int = 0) -> pd.Series:
    s = s.dropna().copy()
    s.index = s.index + pd.Timedelta(days=lag_days)
    s = s[~s.index.duplicated(keep="last")]
    return s.reindex(idx.union(s.index)).ffill().reindex(idx)


def _rsi(p: pd.Series, n=14):
    d = p.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def _price_feats(p: pd.Series, name: str, grp: str) -> dict:
    lp = np.log(p)
    r1 = lp.diff()
    return {f"{grp}__{name}_ret1": r1, f"{grp}__{name}_ret5": lp.diff(5), f"{grp}__{name}_ret20": lp.diff(20),
            f"{grp}__{name}_vol20": r1.rolling(20).std() * np.sqrt(252),
            f"{grp}__{name}_ma50gap": p / p.rolling(50).mean() - 1}


def vix_expiry_dates(start="1990-01-01", end="2035-12-31"):
    """VIX derivatives expire on the Wednesday 30 days before the 3rd Friday of the next month."""
    out = []
    for m in pd.date_range(start, end, freq="MS"):
        nxt = m + pd.DateOffset(months=1)
        fridays = pd.date_range(nxt, nxt + pd.DateOffset(days=27), freq="W-FRI")
        out.append(fridays[2] - pd.Timedelta(days=30))
    return pd.DatetimeIndex(out)


def build_features(start="1990-01-01", verbose=True):
    """Returns (X DataFrame, vix Series, spx Series). Index = VIX trading days."""
    vix_ohlc = yahoo("^VIX", start=start, ohlc=True)
    spx_ohlc = yahoo("^GSPC", start=start, ohlc=True)
    idx = vix_ohlc.index[vix_ohlc["Close"].notna()]
    vix = vix_ohlc["Close"].reindex(idx)
    spx = spx_ohlc["Close"].reindex(idx).ffill()
    F = {}

    # ---- VIX technicals ("Vix Tech") ----
    lv = np.log(vix)
    F.update({"vix__level": vix, "vix__ret1": lv.diff(), "vix__ret5": lv.diff(5), "vix__ret20": lv.diff(20),
              "vix__ma5gap": vix / vix.rolling(5).mean() - 1, "vix__ma22gap": vix / vix.rolling(22).mean() - 1,
              "vix__har_d": vix, "vix__har_w": vix.rolling(5).mean(), "vix__har_m": vix.rolling(22).mean(),
              "vix__rsi14": _rsi(vix), "vix__z60": (vix - vix.rolling(60).mean()) / vix.rolling(60).std(),
              "vix__stoch22": (vix - vix.rolling(22).min()) / (vix.rolling(22).max() - vix.rolling(22).min()),
              "vix__days_since_max22": vix.rolling(22).apply(lambda a: 21 - np.argmax(a), raw=True),
              "vix__days_since_min22": vix.rolling(22).apply(lambda a: 21 - np.argmin(a), raw=True)})
    vh, vl, vo = (vix_ohlc[c].reindex(idx) for c in ("High", "Low", "Open"))
    F["vix__hl_range"] = np.log(vh / vl).where(vh > vl)
    F["vix__open_to_close"] = np.log(vix / vo).where(vo > 0)

    # ---- S&P 500 technicals ("SPX Tech" / "SPX Member Tech") ----
    r = np.log(spx).diff()
    sh, sl = spx_ohlc["High"].reindex(idx), spx_ohlc["Low"].reindex(idx)
    sv = spx_ohlc["Volume"].reindex(idx).replace(0, np.nan)
    ema12, ema26 = spx.ewm(span=12).mean(), spx.ewm(span=26).mean()
    macd = ema12 - ema26
    ma20, sd20 = spx.rolling(20).mean(), spx.rolling(20).std()
    hl = np.log(sh / sl).where(sh > sl)
    F.update({"spx__ret1": r, "spx__ret5": np.log(spx).diff(5), "spx__ret20": np.log(spx).diff(20),
              "spx__rv5": r.rolling(5).std() * np.sqrt(252) * 100, "spx__rv21": r.rolling(21).std() * np.sqrt(252) * 100,
              "spx__parkinson21": np.sqrt((hl ** 2).rolling(21).mean() / (4 * np.log(2)) * 252) * 100,
              "spx__hl_range": hl, "spx__rsi14": _rsi(spx), "spx__macd_hist": (macd - macd.ewm(span=9).mean()) / spx,
              "spx__bollinger_b": (spx - (ma20 - 2 * sd20)) / (4 * sd20),
              "spx__drawdown252": spx / spx.rolling(252).max() - 1,
              "spx__new_high252": (spx >= spx.rolling(252).max()).astype(float),
              "spx__new_low252": (spx <= spx.rolling(252).min()).astype(float),
              "spx__ma200gap": spx / spx.rolling(200).mean() - 1,
              "spx__volume_chg": np.log(sv / sv.rolling(20).mean()),
              "spx__vrp_proxy": vix - r.rolling(21).std() * np.sqrt(252) * 100})

    # ---- other indices, world equity, major equities ----
    for mp, grp in ((YAHOO_INDICES, "index"), (YAHOO_WORLD, "world"), (YAHOO_EQUITIES, "equity")):
        px = yahoo(list(mp), start=start)
        for t, nm in mp.items():
            if t in px and t != "^GSPC":
                F.update(_price_feats(_asof(px[t], idx), nm, grp))

    # ---- yields (Yahoo, %) ----
    yl = yahoo(list(YAHOO_YIELDS), start=start)
    for t, nm in YAHOO_YIELDS.items():
        if t in yl:
            s = _asof(yl[t], idx)
            F.update({f"bond__{nm}_level": s, f"bond__{nm}_d1": s.diff(), f"bond__{nm}_d5": s.diff(5)})
    if "^TNX" in yl and "^IRX" in yl:
        F["bond__term_10y_3m"] = _asof(yl["^TNX"], idx) - _asof(yl["^IRX"], idx)

    # ---- FX ----
    fx = yahoo(list(YAHOO_FX), start=start)
    if "DX-Y.NYB" in fx:
        F.update(_price_feats(_asof(fx["DX-Y.NYB"], idx, lag_days=1), "DXY", "fx"))

    # ---- FRED daily (lag 1 day) ----
    fd = fred(FRED_DAILY)
    g = {c: _asof(fd[c], idx, lag_days=1) for c in fd.columns}
    for c in ("DGS2", "DGS10", "DTB3", "T10Y2Y", "T10Y3M"):
        if c in g:
            F.update({f"bond__{c}_level": g[c], f"bond__{c}_d5": g[c].diff(5)})
    if "DBAA" in g and "DAAA" in g:
        F["credit__baa_aaa"] = g["DBAA"] - g["DAAA"]
        F["credit__baa_aaa_d5"] = F["credit__baa_aaa"].diff(5)
    if "DBAA" in g and "DGS10" in g:
        F["credit__baa_10y"] = g["DBAA"] - g["DGS10"]
        F["credit__baa_10y_d5"] = F["credit__baa_10y"].diff(5)
    if "DCOILWTICO" in g:
        oil = g["DCOILWTICO"]
        F.update({"commodity__wti_ret1": oil.pct_change(fill_method=None).clip(-0.5, 0.5),
                  "commodity__wti_ret5": oil.pct_change(5, fill_method=None).clip(-0.8, 0.8),
                  "commodity__wti_ret20": oil.pct_change(20, fill_method=None).clip(-0.9, 0.9)})
    for c in ("DEXJPUS", "DEXUSUK", "DEXSZUS", "DEXCAUS"):
        if c in g:
            F[f"fx__{c}_ret1"] = np.log(g[c]).diff()
            F[f"fx__{c}_ret5"] = np.log(g[c]).diff(5)
    if "USEPUINDXD" in g:
        e = np.log(g["USEPUINDXD"].clip(lower=1))
        F["macro__epu_log"] = e
        F["macro__epu_ma5"] = e.rolling(5).mean()

    # ---- FRED weekly / monthly macro, shifted to release dates ----
    wk = fred(list(FRED_WEEKLY))
    for c, lag in FRED_WEEKLY.items():
        if c not in wk:
            continue
        s = wk[c].dropna()
        if c in ("ICSA", "CCSA"):
            F[f"macro__{c}_log"] = _asof(np.log(s), idx, lag)
            F[f"macro__{c}_wchg"] = _asof(np.log(s).diff(), idx, lag)        # weekly change
            F[f"macro__{c}_4wchg"] = _asof(np.log(s).diff(4), idx, lag)
        else:
            F[f"macro__{c}_level"] = _asof(s, idx, lag)
            F[f"macro__{c}_wchg"] = _asof(s.diff(), idx, lag)
    mo = fred(list(FRED_MONTHLY))
    for c, lag in FRED_MONTHLY.items():
        if c not in mo:
            continue
        s = mo[c].dropna()
        if c in ("UNRATE", "UMCSENT"):
            F[f"macro__{c}_level"] = _asof(s, idx, lag)
            F[f"macro__{c}_mchg"] = _asof(s.diff(), idx, lag)
        else:
            F[f"macro__{c}_yoy"] = _asof(np.log(s).diff(12), idx, lag)
            F[f"macro__{c}_mchg"] = _asof(np.log(s).diff(), idx, lag)

    # ---- seasonality ----
    d = pd.Series(idx, index=idx)
    exp = vix_expiry_dates(start)
    pos = np.searchsorted(exp.values, idx.values, side="left")
    pos = np.clip(pos, 0, len(exp) - 1)
    F.update({"season__day_of_week": d.dt.dayofweek.astype(float), "season__day_of_month": d.dt.day.astype(float),
              "season__week_of_year": d.dt.isocalendar().week.astype(float).to_numpy(),
              "season__month": d.dt.month.astype(float),
              "season__days_to_vix_expiry": (exp.values[pos] - idx.values) / np.timedelta64(1, "D")})

    X = pd.DataFrame(F, index=idx).replace([np.inf, -np.inf], np.nan)
    if verbose:
        print(f"Built {X.shape[1]} features on {len(X)} days ({idx.min().date()} .. {idx.max().date()})")
    return X, vix, spx


def feature_group(name: str) -> str:
    return name.split("__")[0]
