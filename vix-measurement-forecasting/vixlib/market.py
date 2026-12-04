"""Free market data: Yahoo Finance (yfinance) and FRED (public CSV endpoint; an optional API key is a fallback).

Everything is cached under data_cache/ so re-runs are fast and reproducible.
"""
from __future__ import annotations

import io
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .common import cachedir


def _cache_ok(f: Path, max_age_hours: float) -> bool:
    return f.exists() and (time.time() - f.stat().st_mtime) < max_age_hours * 3600


def yahoo(tickers, start="1990-01-01", end=None, field="Close", max_age_hours=12,
          ohlc=False) -> pd.DataFrame:
    """Daily prices for one or many tickers. Returns a DataFrame (date x ticker).

    With ohlc=True and a single ticker, returns Open/High/Low/Close/Volume columns.
    """
    if isinstance(tickers, str):
        tickers = [tickers]
    out = {}
    for t in tickers:
        f = cachedir("yahoo") / f"{t.replace('^', '_').replace('=', '_')}.csv"
        if _cache_ok(f, max_age_hours):
            df = pd.read_csv(f, index_col=0, parse_dates=True)
        else:
            import yfinance as yf
            df = None
            for attempt in range(3):
                try:
                    df = yf.download(t, start=start, end=end, auto_adjust=True, progress=False,
                                     threads=False)
                    if isinstance(df.columns, pd.MultiIndex):
                        lvl = 1 if t in df.columns.get_level_values(-1) else 0
                        df = df.xs(t, axis=1, level=-1) if lvl else df.droplevel(-1, axis=1)
                    if len(df):
                        break
                except Exception as e:  # network hiccup / rate limit
                    print(f"  yahoo {t}: {e}; retrying")
                    time.sleep(2 + 3 * attempt)
            if df is None or df.empty:
                print(f"  WARNING: no Yahoo data for {t}")
                continue
            df.index = pd.to_datetime(df.index).tz_localize(None)
            df.to_csv(f)
        df = df[df.index >= pd.Timestamp(start)]
        if end is not None:
            df = df[df.index <= pd.Timestamp(end)]
        if ohlc and len(tickers) == 1:
            return df
        if field in df.columns:
            out[t] = df[field]
    return pd.DataFrame(out).sort_index()


# ---------------------------------------------------------------------------------
# FRED: three routes, tried in order, with short timeouts. A route that times out twice
# is abandoned for the rest of the run, so a blocked endpoint costs seconds, not hours.
#   1. official API (needs a free key: https://fredaccount.stlouisfed.org/apikey)
#      -> set environment variable FRED_API_KEY or FRED_API_KEY in config.py
#   2. https://fred.stlouisfed.org/graph/fredgraph.csv?id=SID   (no key)
#   3. https://fred.stlouisfed.org/data/SID.txt                  (no key)
# You can also drop a CSV downloaded by hand from the series page into data_cache/fred/SID.csv
# ---------------------------------------------------------------------------------
_FRED_HEADERS = {
    "User-Agent": ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
                   "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"),
    "Accept": "text/csv,text/plain,application/json;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}
_FRED_FAILS: dict = {}
_FRED_DEAD: set = set()
_FRED_MISSING: list = []


def _fred_key():
    import os
    k = os.environ.get("FRED_API_KEY", "").strip()
    if not k:
        try:
            import config  # project-level config.py
            k = (getattr(config, "FRED_API_KEY", "") or "").strip()
        except Exception:
            k = ""
    return k


def _fred_api(sess, sid, key):
    r = sess.get("https://api.stlouisfed.org/fred/series/observations",
                 params={"series_id": sid, "api_key": key, "file_type": "json"}, timeout=(10, 30))
    r.raise_for_status()
    obs = r.json()["observations"]
    return "observation_date," + sid + "\n" + "\n".join(f"{o['date']},{o['value']}" for o in obs)


def _fred_csv(sess, sid, key=None):
    r = sess.get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}", timeout=(10, 25),
                 headers={"Referer": f"https://fred.stlouisfed.org/series/{sid}"})
    r.raise_for_status()
    if "," not in r.text.splitlines()[0]:
        raise ValueError("not a CSV response")
    return r.text


def _fred_txt(sess, sid, key=None):
    r = sess.get(f"https://fred.stlouisfed.org/data/{sid}.txt", timeout=(10, 25))
    r.raise_for_status()
    return parse_fred_txt(r.text, sid)


def parse_fred_txt(text: str, sid: str) -> str:
    """FRED /data/SID.txt: a header block, then 'DATE  VALUE' rows -> two-column CSV text."""
    lines = text.splitlines()
    i = next(k for k, l in enumerate(lines) if l.strip().upper().startswith(("DATE", "OBSERVATION_DATE")))
    rows = []
    for l in lines[i + 1:]:
        parts = l.split()
        if len(parts) >= 2:
            rows.append(f"{parts[0]},{parts[1]}")
    return "observation_date," + sid + "\n" + "\n".join(rows)


def fred(series_ids, max_age_hours=24) -> pd.DataFrame:
    """FRED series (date-indexed DataFrame, one column per series id), cached in data_cache/fred."""
    import requests
    if isinstance(series_ids, str):
        series_ids = [series_ids]
    key = _fred_key()
    routes = ([("api", _fred_api)] if key else []) + [("csv", _fred_csv), ("txt", _fred_txt)]
    sess = requests.Session()
    sess.headers.update(_FRED_HEADERS)
    out = {}
    for sid in series_ids:
        f = cachedir("fred") / f"{sid}.csv"
        if not _cache_ok(f, max_age_hours):
            txt = None
            for name, fn in routes:
                if name in _FRED_DEAD:
                    continue
                try:
                    txt = fn(sess, sid, key)
                    _FRED_FAILS[name] = 0
                    break
                except Exception as e:
                    _FRED_FAILS[name] = _FRED_FAILS.get(name, 0) + 1
                    msg = str(e).split("(")[0][:80]
                    print(f"  FRED {sid} via {name} failed ({type(e).__name__}: {msg})")
                    if _FRED_FAILS[name] >= 2:
                        _FRED_DEAD.add(name)
                        print(f"  -> giving up on FRED route '{name}' for this run")
            if txt is None:
                if f.exists():
                    print(f"  using older cached copy of {sid}")
                else:
                    print(f"  WARNING: FRED {sid} unavailable - continuing without it")
                    _FRED_MISSING.append(sid)
                    continue
            else:
                f.write_text(txt)
        df = pd.read_csv(f)
        s = pd.to_numeric(df.iloc[:, 1].replace(".", np.nan), errors="coerce")
        s.index = pd.to_datetime(df.iloc[:, 0])
        out[sid] = s
    return pd.DataFrame(out).sort_index()


def fred_missing() -> list:
    return list(_FRED_MISSING)
