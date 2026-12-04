"""NSE data access.

1. F&O bhavcopy (end-of-day, every contract)        -> historical India VIX replication
   - UDiFF format (from 8 Jul 2024):
     https://nsearchives.nseindia.com/content/fo/BhavCopy_NSE_FO_0_0_0_YYYYMMDD_F_0000.csv.zip
   - legacy format (before Jul 2024):
     https://nsearchives.nseindia.com/content/historical/DERIVATIVES/YYYY/MON/foDDMONYYYYbhav.csv.zip
2. Live option chain (best bid / best ask per strike) -> real-time India VIX replication
3. Official India VIX (live + history)                -> benchmark

NSE blocks scripted traffic that does not look like a browser, so we use a browser user
agent, visit the home page first to pick up cookies, and pause between requests.
Only NIFTY rows of each bhavcopy are kept in the cache (small csv.gz per day).
"""
from __future__ import annotations

import io
import json
import time
import zipfile
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd

from .common import cachedir, nse_session

UDIFF_START = date(2024, 7, 8)
_SESSION = None


def session(warm=True):
    global _SESSION
    if _SESSION is None:
        _SESSION = nse_session()
        if warm:
            try:
                _SESSION.get("https://www.nseindia.com/", timeout=20)
                _SESSION.get("https://www.nseindia.com/option-chain", timeout=20)
            except Exception as e:
                print(f"  (NSE warm-up failed: {e})")
    return _SESSION


# ----------------------------------------------------------------------------------
# Bhavcopy
# ----------------------------------------------------------------------------------
def _bhav_urls(d: date):
    if d >= UDIFF_START:
        yield f"https://nsearchives.nseindia.com/content/fo/BhavCopy_NSE_FO_0_0_0_{d:%Y%m%d}_F_0000.csv.zip"
    mon = d.strftime("%b").upper()
    yield f"https://nsearchives.nseindia.com/content/historical/DERIVATIVES/{d:%Y}/{mon}/fo{d:%d}{mon}{d:%Y}bhav.csv.zip"
    if d < UDIFF_START:
        yield f"https://nsearchives.nseindia.com/content/fo/BhavCopy_NSE_FO_0_0_0_{d:%Y%m%d}_F_0000.csv.zip"


def _pick(cols, *cands):
    low = {c.lower().strip(): c for c in cols}
    for c in cands:
        if c.lower() in low:
            return low[c.lower()]
    return None


def normalise_bhav(raw: pd.DataFrame, symbol="NIFTY") -> pd.DataFrame:
    """Map either bhavcopy format onto one schema:
    date, kind (OPT/FUT), expiry, strike, opt (CE/PE/''), close, settle, volume, oi, underlying
    """
    c = raw.columns
    if _pick(c, "TckrSymb"):                      # UDiFF
        sym = _pick(c, "TckrSymb"); tp = _pick(c, "FinInstrmTp")
        df = raw[raw[sym].astype(str).str.strip() == symbol].copy()
        kind = df[tp].astype(str).str.strip().map({"IDO": "OPT", "IDF": "FUT"})
        out = pd.DataFrame({
            "date": pd.to_datetime(df[_pick(c, "TradDt")]).dt.date,
            "kind": kind,
            "expiry": pd.to_datetime(df[_pick(c, "XpryDt", "FininstrmActlXpryDt")]).dt.date,
            "strike": pd.to_numeric(df[_pick(c, "StrkPric")], errors="coerce"),
            "opt": df[_pick(c, "OptnTp")].fillna("").astype(str).str.strip(),
            "close": pd.to_numeric(df[_pick(c, "ClsPric")], errors="coerce"),
            "last": pd.to_numeric(df[_pick(c, "LastPric")], errors="coerce") if _pick(c, "LastPric") else np.nan,
            "settle": pd.to_numeric(df[_pick(c, "SttlmPric")], errors="coerce"),
            "volume": pd.to_numeric(df[_pick(c, "TtlTradgVol")], errors="coerce"),
            "oi": pd.to_numeric(df[_pick(c, "OpnIntrst")], errors="coerce"),
            "underlying": pd.to_numeric(df[_pick(c, "UndrlygPric")], errors="coerce"),
        })
    else:                                         # legacy
        sym = _pick(c, "SYMBOL"); ins = _pick(c, "INSTRUMENT")
        df = raw[(raw[sym].astype(str).str.strip() == symbol)
                 & raw[ins].astype(str).str.strip().isin(["OPTIDX", "FUTIDX"])].copy()
        out = pd.DataFrame({
            "date": pd.to_datetime(df[_pick(c, "TIMESTAMP")], format="mixed", dayfirst=True).dt.date,
            "kind": df[ins].astype(str).str.strip().map({"OPTIDX": "OPT", "FUTIDX": "FUT"}),
            "expiry": pd.to_datetime(df[_pick(c, "EXPIRY_DT")], format="mixed", dayfirst=True).dt.date,
            "strike": pd.to_numeric(df[_pick(c, "STRIKE_PR")], errors="coerce"),
            "opt": df[_pick(c, "OPTION_TYP")].astype(str).str.strip().replace({"XX": ""}),
            "close": pd.to_numeric(df[_pick(c, "CLOSE")], errors="coerce"),
            "last": np.nan,
            "settle": pd.to_numeric(df[_pick(c, "SETTLE_PR")], errors="coerce"),
            "volume": pd.to_numeric(df[_pick(c, "CONTRACTS")], errors="coerce"),
            "oi": pd.to_numeric(df[_pick(c, "OPEN_INT")], errors="coerce"),
            "underlying": np.nan,
        })
    return out.dropna(subset=["kind"]).reset_index(drop=True)


def bhavcopy(d: date, symbol="NIFTY", verbose=True) -> pd.DataFrame | None:
    """NIFTY futures & options for trade date d (None if holiday / not available)."""
    f = cachedir("bhav") / f"{symbol}_{d:%Y%m%d}.csv.gz"
    miss = cachedir("bhav") / f"missing_{d:%Y%m%d}"
    if f.exists():
        df = pd.read_csv(f, parse_dates=["date", "expiry"])
        df["date"] = df["date"].dt.date
        df["expiry"] = df["expiry"].dt.date
        df["opt"] = df["opt"].fillna("")
        return df
    if miss.exists() or d.weekday() >= 5:
        return None
    s = session()
    for url in _bhav_urls(d):
        try:
            r = s.get(url, timeout=60)
        except Exception as e:
            if verbose:
                print(f"  {d}: {e}")
            continue
        if r.status_code == 200 and r.content[:2] == b"PK":
            with zipfile.ZipFile(io.BytesIO(r.content)) as z:
                name = [n for n in z.namelist() if n.lower().endswith(".csv")][0]
                raw = pd.read_csv(z.open(name), low_memory=False)
            df = normalise_bhav(raw, symbol)
            df.to_csv(f, index=False, compression="gzip")
            time.sleep(0.4)
            return df
        time.sleep(0.4)
    if date.today() - d > timedelta(days=3):
        miss.touch()          # remember holidays so we do not ask again
    if verbose:
        print(f"  {d}: no bhavcopy (holiday or not yet published)")
    return None


def chain_from_bhav(day: pd.DataFrame, expiry: date, price="close"):
    """Option chain for one expiry from a bhavcopy -> columns used by indiavix.prepare_chain.

    price='close'  : closing price, usable only if the contract traded (volume > 0)
    price='settle' : NSE settlement price (theoretical for untraded strikes), always usable
    """
    o = day[(day["kind"] == "OPT") & (day["expiry"] == expiry)]
    calls = o[o["opt"] == "CE"].set_index("strike")
    puts = o[o["opt"] == "PE"].set_index("strike")
    K = sorted(set(calls.index) | set(puts.index))
    ch = pd.DataFrame({"strike": K})
    for side, t in (("call", calls), ("put", puts)):
        px = t[price].reindex(K) if price in t else pd.Series(np.nan, index=K)
        vol = t["volume"].reindex(K).fillna(0)
        ch[f"{side}_price"] = px.to_numpy(float)
        ok = px.to_numpy(float) > 0
        if price == "close":
            ok &= vol.to_numpy(float) > 0
        ch[f"{side}_ok"] = ok
    return ch


def futures_price(day: pd.DataFrame, expiry: date, field="close"):
    f = day[(day["kind"] == "FUT") & (day["expiry"] == expiry)]
    if f.empty:
        return np.nan
    return float(f[field].iloc[0])


def parity_forward(chain: pd.DataFrame, R: float, T: float):
    """CBOE-style forward: F = K* + e^{RT}(C - P) at the strike where |C - P| is smallest."""
    c = chain.dropna(subset=["call_price", "put_price"])
    c = c[(c["call_price"] > 0) & (c["put_price"] > 0)]
    if c.empty:
        return np.nan
    i = (c["call_price"] - c["put_price"]).abs().idxmin()
    return float(c.loc[i, "strike"] + np.exp(R * T) * (c.loc[i, "call_price"] - c.loc[i, "put_price"]))


# ----------------------------------------------------------------------------------
# Official India VIX
# ----------------------------------------------------------------------------------
def india_vix_history(start: date, end: date) -> pd.Series:
    """Daily close of the official India VIX. Tries Yahoo (^INDIAVIX), then NSE's API,
    then a manual CSV saved as data_cache/indiavix_manual.csv (columns Date, Close)."""
    manual = cachedir() / "indiavix_manual.csv"
    if manual.exists():
        m = pd.read_csv(manual)
        dcol = [c for c in m.columns if "date" in c.lower()][0]
        ccol = [c for c in m.columns if "close" in c.lower()][0]
        s = pd.Series(pd.to_numeric(m[ccol], errors="coerce").to_numpy(),
                      index=pd.to_datetime(m[dcol], dayfirst=True, format="mixed")).sort_index()
        return s.loc[str(start):str(end)].rename("INDIAVIX")
    try:
        from .market import yahoo
        s = yahoo("^INDIAVIX", start=str(start - timedelta(days=5)))["^INDIAVIX"].dropna()
        if len(s) > 5:
            return s.loc[str(start):str(end)].rename("INDIAVIX")
    except Exception as e:
        print(f"  Yahoo ^INDIAVIX failed: {e}")
    # NSE API, in chunks of <= 1 year
    s = session()
    parts = []
    a = start
    while a <= end:
        b = min(end, a + timedelta(days=360))
        url = (f"https://www.nseindia.com/api/historical/vixhistory?from={a:%d-%m-%Y}&to={b:%d-%m-%Y}")
        try:
            js = s.get(url, timeout=30).json()
            rows = js.get("data", [])
            for r in rows:
                dt = r.get("EOD_TIMESTAMP") or r.get("TIMESTAMP")
                cl = r.get("EOD_CLOSE_INDEX_VAL") or r.get("CLOSE")
                parts.append((pd.to_datetime(dt, dayfirst=True, format="mixed"), float(cl)))
        except Exception as e:
            print(f"  NSE vixhistory {a}..{b} failed: {e}")
        a = b + timedelta(days=1)
        time.sleep(0.5)
    if not parts:
        raise RuntimeError("Could not get official India VIX history. Download it from "
                           "https://www.nseindia.com/reports-indices-historical-vix and save as "
                           "data_cache/indiavix_manual.csv")
    return pd.Series(dict(parts)).sort_index().rename("INDIAVIX")


def india_vix_live():
    """(value, timestamp string) of the official India VIX right now."""
    s = session()
    try:
        js = s.get("https://www.nseindia.com/api/allIndices", timeout=20).json()
        for r in js.get("data", []):
            if str(r.get("index", "")).upper().replace(" ", "") == "INDIAVIX":
                return float(r["last"]), js.get("timestamp", "")
    except Exception as e:
        print(f"  allIndices failed: {e}")
    return np.nan, ""


# ----------------------------------------------------------------------------------
# Live option chain
# ----------------------------------------------------------------------------------
def _records_to_frame(records, expiry_key="expiryDate"):
    rows = []
    for r in records:
        exp = r.get(expiry_key) or r.get("expiryDates") or r.get("expiry")
        k = r.get("strikePrice")
        row = {"expiry": exp, "strike": k}
        for side, key in (("call", "CE"), ("put", "PE")):
            d = r.get(key) or {}
            row[f"{side}_bid"] = d.get("bidprice", d.get("buyPrice1", np.nan))
            row[f"{side}_ask"] = d.get("askPrice", d.get("sellPrice1", np.nan))
            row[f"{side}_ltp"] = d.get("lastPrice", np.nan)
            row[f"{side}_iv"] = d.get("impliedVolatility", np.nan)
            row[f"{side}_oi"] = d.get("openInterest", np.nan)
            row[f"{side}_volume"] = d.get("totalTradedVolume", np.nan)
            if "underlyingValue" in d:
                row["underlying"] = d["underlyingValue"]
        rows.append(row)
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["expiry"] = pd.to_datetime(df["expiry"], format="mixed", dayfirst=True).dt.date
    for c in df.columns:
        if c != "expiry":
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def option_chain_live(symbol="NIFTY", expiries_wanted=None):
    """Best bid/ask for every strike of the requested expiries.

    Tries the classic endpoint (/api/option-chain-indices) and, if NSE has switched it
    off, the newer /api/option-chain-v3 endpoint (one call per expiry).
    Returns (DataFrame, meta dict with 'timestamp', 'underlying', 'expiries').
    """
    s = session()
    meta = {}
    try:
        js = s.get(f"https://www.nseindia.com/api/option-chain-indices?symbol={symbol}", timeout=30).json()
        rec = js.get("records", {})
        df = _records_to_frame(rec.get("data", []))
        if not df.empty:
            meta = {"timestamp": rec.get("timestamp"), "underlying": rec.get("underlyingValue"),
                    "expiries": [pd.to_datetime(e, dayfirst=True).date() for e in rec.get("expiryDates", [])]}
            return df, meta
    except Exception as e:
        print(f"  classic option-chain endpoint failed: {e}")
    # v3 endpoint
    info = s.get(f"https://www.nseindia.com/api/option-chain-contract-info?symbol={symbol}", timeout=30).json()
    exps = [pd.to_datetime(e, dayfirst=True, format="mixed").date() for e in info.get("expiryDates", [])]
    want = expiries_wanted or exps
    frames = []
    for e in want:
        url = (f"https://www.nseindia.com/api/option-chain-v3?type=Indices&symbol={symbol}"
               f"&expiry={e:%d-%b-%Y}")
        js = s.get(url, timeout=30).json()
        rec = js.get("records", {})
        f = _records_to_frame(rec.get("data", []))
        if f.empty:
            continue
        f["expiry"] = e
        frames.append(f)
        meta = {"timestamp": rec.get("timestamp"), "underlying": rec.get("underlyingValue")}
        time.sleep(0.5)
    meta["expiries"] = exps
    if not frames:
        raise RuntimeError("NSE option chain returned no data (market closed or endpoint changed). "
                           "Use --csv-near/--csv-next with the CSV downloaded from nseindia.com/option-chain")
    return pd.concat(frames, ignore_index=True), meta


def futures_live(symbol="NIFTY"):
    """{expiry: last traded price} for index futures."""
    s = session()
    out = {}
    try:
        js = s.get(f"https://www.nseindia.com/api/quote-derivative?symbol={symbol}", timeout=30).json()
        for st in js.get("stocks", []):
            md = st.get("metadata", {})
            if str(md.get("instrumentType", "")).lower().startswith("index fut"):
                e = pd.to_datetime(md.get("expiryDate"), dayfirst=True, format="mixed").date()
                out[e] = float(md.get("lastPrice"))
    except Exception as e:
        print(f"  futures quote failed: {e}")
    return out


def read_chain_csv(path) -> pd.DataFrame:
    """Parse the CSV that the NSE option-chain web page lets you download.

    Layout: CALLS (OI, CHNG IN OI, VOLUME, IV, LTP, CHNG, BID QTY, BID, ASK, ASK QTY) |
    STRIKE | PUTS (BID QTY, BID, ASK, ASK QTY, CHNG, LTP, IV, VOLUME, CHNG IN OI, OI).
    """
    raw = pd.read_csv(path, header=None, dtype=str)
    hdr_row = raw.index[raw.apply(lambda r: r.astype(str).str.upper().str.strip().eq("STRIKE").any(), axis=1)][0]
    hdr = raw.loc[hdr_row].astype(str).str.upper().str.strip().tolist()
    s = hdr.index("STRIKE")
    body = raw.loc[hdr_row + 1:].reset_index(drop=True)

    def num(col):
        return pd.to_numeric(body[col].astype(str).str.replace(",", "").str.strip()
                             .replace({"-": np.nan, "nan": np.nan}), errors="coerce")
    df = pd.DataFrame({"strike": num(s), "call_bid": num(s - 3), "call_ask": num(s - 2),
                       "put_bid": num(s + 2), "put_ask": num(s + 3),
                       "call_ltp": num(s - 6), "put_ltp": num(s + 6)})
    return df.dropna(subset=["strike"]).reset_index(drop=True)
