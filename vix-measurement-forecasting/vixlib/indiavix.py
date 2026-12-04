"""
India VIX calculator -- a direct implementation of the NSE India VIX White Paper.

Pipeline for one expiry (near or next month):
    1. Order book (bid/ask per strike, calls and puts)  ->  mid quote and relative spread
    2. Quotes with spread > 30 % (or missing / zero) are "inappropriate"
    3. Remaining strikes are knot points; inappropriate strikes lying *inside* the knot
       range are re-priced with a natural cubic spline (M1 = Mn = 0); strikes outside the
       knot range are dropped.  A side needs >= 3 OTM/ATM knot points.
    4. K0 = strike immediately below the forward F (NIFTY futures price)
    5. Q(K) = put mid for K < K0, call mid for K > K0, average of the two at K0
    6. sigma^2 = (2/T) * sum(dK/K^2 * e^(RT) * Q(K)) - (1/T) * (F/K0 - 1)^2
Then the near and next month variances are interpolated (in total variance, minutes)
to a constant 30-day maturity and India VIX = 100 * sqrt(annualised variance).

The same functions also work with end-of-day data (close prices instead of bid/ask):
pass `call_price` / `put_price` columns and a boolean `call_ok` / `put_ok` column that
marks which closes are usable (e.g. contract actually traded that day).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, date, time, timedelta

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline

N365 = 525_600      # minutes in a 365-day year
N30 = 43_200        # minutes in 30 days
MARKET_CLOSE = time(15, 30)


# --------------------------------------------------------------------------------------
# Time to expiry
# --------------------------------------------------------------------------------------
def minutes_to_expiry(now: datetime, expiry: date, close: time = MARKET_CLOSE) -> float:
    """White paper: T = M_current_day + M_settlement_day + M_other_days (in minutes).

    M_current_day  = minutes from `now` to midnight
    M_settlement   = minutes from midnight to 15:30 on expiry day (= 930)
    M_other_days   = 1440 * number of full days in between
    which is simply the number of minutes between `now` and expiry 15:30.
    """
    exp_dt = datetime.combine(expiry, close)
    return (exp_dt - now).total_seconds() / 60.0


# --------------------------------------------------------------------------------------
# Quote cleaning and spline
# --------------------------------------------------------------------------------------
def mid_and_spread(bid, ask):
    bid = np.asarray(bid, dtype=float)
    ask = np.asarray(ask, dtype=float)
    valid = (bid > 0) & (ask > 0) & (ask >= bid)
    mid = np.where(valid, (bid + ask) / 2.0, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        spread = np.where(valid, (ask - bid) / mid, np.nan)
    return mid, spread


def spline_fill(strikes: np.ndarray, values: np.ndarray, ok: np.ndarray):
    """Natural cubic spline through the knot points (ok == True).

    Returns (filled_values, status) where status is one of
    'quote' (original quote used), 'spline' (re-priced), 'dropped' (outside knot range).
    """
    strikes = np.asarray(strikes, dtype=float)
    values = np.asarray(values, dtype=float)
    ok = np.asarray(ok, dtype=bool) & np.isfinite(values)
    out = values.copy()
    status = np.where(ok, "quote", "dropped").astype(object)
    if ok.sum() < 2:
        out[~ok] = np.nan
        return out, status
    kx, ky = strikes[ok], values[ok]
    lo, hi = kx.min(), kx.max()
    if ok.sum() >= 3:
        cs = CubicSpline(kx, ky, bc_type="natural")
    else:  # two knots -> natural spline degenerates to a straight line
        cs = lambda x: np.interp(x, kx, ky)  # noqa: E731
    inside = (~ok) & (strikes > lo) & (strikes < hi)
    out[inside] = cs(strikes[inside])
    status[inside] = "spline"
    out[(~ok) & ~inside] = np.nan
    return out, status


def spline_coefficients(strikes, values):
    """White-paper form S_j(x) = a_j (x-x_j)^3 + b_j (x-x_j)^2 + c_j (x-x_j) + d_j.

    Solves the tridiagonal system for M_j explicitly (as in section 4.2.6) -- used only to
    print the paper's table and show the hand method agrees with scipy.
    """
    x = np.asarray(strikes, float)
    y = np.asarray(values, float)
    n = len(x)
    h = np.diff(x)
    B = np.diff(y) / h
    A = np.zeros((n - 2, n - 2))
    rhs = np.zeros(n - 2)
    for r in range(n - 2):           # equation for knot j = r + 1 (0-based)
        j = r + 1
        A[r, r] = 2 * (h[j - 1] + h[j])
        if r > 0:
            A[r, r - 1] = h[j - 1]
        if r < n - 3:
            A[r, r + 1] = h[j]
        rhs[r] = 6 * (B[j] - B[j - 1])
    M = np.zeros(n)
    M[1:-1] = np.linalg.solve(A, rhs)
    a = (M[1:] - M[:-1]) / (6 * h)
    b = M[:-1] / 2
    c = B - (2 * h * M[:-1] + h * M[1:]) / 6
    d = y[:-1]
    return pd.DataFrame({"x_j": x[:-1], "h_j": h, "B_j": B, "M_j": M[:-1],
                         "a_j": a, "b_j": b, "c_j": c, "d_j": d})


# --------------------------------------------------------------------------------------
# One expiry -> sigma^2
# --------------------------------------------------------------------------------------
@dataclass
class ExpiryResult:
    sigma2: float
    K0: float
    F: float
    T: float
    R: float
    table: pd.DataFrame = field(repr=False)
    n_strikes: int = 0
    n_spline: int = 0
    n_dropped: int = 0
    note: str = ""


def prepare_chain(chain: pd.DataFrame, spread_cut: float = 0.30) -> pd.DataFrame:
    """Standardise an option chain into strike / call_mid / put_mid / call_ok / put_ok.

    Accepts either bid/ask columns (call_bid, call_ask, put_bid, put_ask) -> white-paper
    filter, or price columns (call_price, put_price [, call_ok, put_ok]) -> EOD mode.
    """
    df = chain.copy()
    df = df.sort_values("strike").reset_index(drop=True)
    for side in ("call", "put"):
        if f"{side}_bid" in df.columns:
            mid, spr = mid_and_spread(df[f"{side}_bid"], df[f"{side}_ask"])
            df[f"{side}_mid"] = mid
            df[f"{side}_spread"] = spr
            df[f"{side}_ok"] = np.isfinite(mid) & (spr <= spread_cut + 1e-12)
        else:
            px = pd.to_numeric(df[f"{side}_price"], errors="coerce").to_numpy(float)
            df[f"{side}_mid"] = np.where(px > 0, px, np.nan)
            ok = df[f"{side}_ok"].to_numpy(bool) if f"{side}_ok" in df.columns else np.ones(len(df), bool)
            df[f"{side}_ok"] = ok & np.isfinite(df[f"{side}_mid"].to_numpy(float))
    return df


def expiry_variance(chain: pd.DataFrame, F: float, T: float, R: float,
                    spread_cut: float = 0.30, min_knots: int = 3,
                    knots: str = "all") -> ExpiryResult:
    """sigma^2 for one expiry, following the white paper step by step.

    knots = 'all'  -> knot points are every acceptable quote of that option type
                      (exactly what the white paper's worked example does)
    knots = 'otm'  -> only OTM/ATM quotes are used as knots (safer for EOD close prices,
                      where deep ITM closes are often stale)
    """
    df = prepare_chain(chain, spread_cut)
    K = df["strike"].to_numpy(float)
    below = K[K <= F]
    if len(below) == 0:
        raise ValueError("no strike below the forward")
    K0 = below.max()

    filled = {}
    for side in ("call", "put"):
        ok = df[f"{side}_ok"].to_numpy(bool)
        otm_side = (K >= K0) if side == "call" else (K <= K0)
        if knots == "otm":
            ok = ok & otm_side
        if (ok & otm_side).sum() < min_knots:
            return ExpiryResult(np.nan, K0, F, T, R, df, note=f"fewer than {min_knots} OTM/ATM knots on {side} side")
        vals, status = spline_fill(K, df[f"{side}_mid"].to_numpy(float), ok)
        df[f"{side}_fit"] = vals
        df[f"{side}_status"] = status
        filled[side] = vals

    # Q(K): OTM puts below K0, OTM calls above K0, average at K0
    Q = np.where(K < K0, df["put_fit"], np.where(K > K0, df["call_fit"], np.nan))
    i0 = np.where(K == K0)[0][0]
    Q[i0] = 0.5 * (df.loc[i0, "call_fit"] + df.loc[i0, "put_fit"])
    df["Q"] = Q
    use = np.isfinite(Q)
    t = df.loc[use, ["strike", "Q"]].reset_index(drop=True)
    k = t["strike"].to_numpy(float)
    dK = np.empty_like(k)
    dK[1:-1] = (k[2:] - k[:-2]) / 2
    dK[0] = k[1] - k[0]
    dK[-1] = k[-1] - k[-2]
    t["dK"] = dK
    t["contribution"] = dK / k ** 2 * np.exp(R * T) * t["Q"]
    total = t["contribution"].sum()
    sigma2 = 2.0 / T * total - 1.0 / T * (F / K0 - 1.0) ** 2

    status_used = np.where(K < K0, df["put_status"], np.where(K > K0, df["call_status"], "quote"))
    res = ExpiryResult(sigma2=sigma2, K0=K0, F=F, T=T, R=R, table=df)
    res.contrib = t
    res.sum_contrib = total
    res.n_strikes = int(use.sum())
    res.n_spline = int(((status_used == "spline") & use).sum())
    res.n_dropped = int((~use).sum())
    return res


def interpolate_30d(s1: float, NT1: float, s2: float, NT2: float) -> float:
    """White paper: sigma^2 = {T1*s1*[(NT2-N30)/(NT2-NT1)] + T2*s2*[(N30-NT1)/(NT2-NT1)]} * N365/N30."""
    T1, T2 = NT1 / N365, NT2 / N365
    w1 = (NT2 - N30) / (NT2 - NT1)
    w2 = (N30 - NT1) / (NT2 - NT1)
    return (T1 * s1 * w1 + T2 * s2 * w2) * N365 / N30


def india_vix(near: ExpiryResult, nxt: ExpiryResult, NT1: float, NT2: float) -> float:
    if not (np.isfinite(near.sigma2) and np.isfinite(nxt.sigma2)):
        return np.nan
    var30 = interpolate_30d(near.sigma2, NT1, nxt.sigma2, NT2)
    return 100.0 * np.sqrt(var30) if var30 > 0 else np.nan


def compute_from_chains(near_chain, next_chain, F1, F2, R1, R2, NT1, NT2, **kw):
    """Convenience wrapper: two chains -> (India VIX, near result, next result)."""
    near = expiry_variance(near_chain, F1, NT1 / N365, R1, **kw)
    nxt = expiry_variance(next_chain, F2, NT2 / N365, R2, **kw)
    return india_vix(near, nxt, NT1, NT2), near, nxt


# --------------------------------------------------------------------------------------
# Expiry selection
# --------------------------------------------------------------------------------------
def monthly_expiries(expiries) -> list[date]:
    """Monthly expiry = last available expiry date in each calendar month."""
    s = pd.Series(sorted(set(pd.to_datetime(list(expiries)).date)))
    if s.empty:
        return []
    key = s.map(lambda d: (d.year, d.month))
    return sorted(s.groupby(key).max().tolist())


def trading_days_left(today: date, expiry: date, holidays=()) -> int:
    """Trading sessions after today up to and including expiry day."""
    return int(np.busday_count(today + timedelta(days=1), expiry + timedelta(days=1),
                               holidays=[np.datetime64(h) for h in holidays]))


def pick_near_next(today: date, expiries, roll_days: int = 3, holidays=()):
    """Near & next monthly expiries; roll forward when <= roll_days trading days remain."""
    m = [e for e in monthly_expiries(expiries) if e > today]
    if m and trading_days_left(today, m[0], holidays) <= roll_days:
        m = m[1:]
    if len(m) < 2:
        return None, None
    return m[0], m[1]
