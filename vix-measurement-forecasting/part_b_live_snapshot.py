"""
Part B -- Real-time India VIX from the live NSE order book, compared with the official index.

Run during market hours (Mon-Fri 09:15-15:30 IST):
    python part_b_live_snapshot.py                    # one snapshot
    python part_b_live_snapshot.py --loop 30 --every 60   # 30 snapshots, one per minute

If NSE's API refuses the connection, download the option chain CSV for the near and next
*monthly* expiries from https://www.nseindia.com/option-chain and run
    python part_b_live_snapshot.py --csv-near near.csv --csv-next next.csv \
        --near-expiry 2026-12-29 --next-expiry 2027-01-25 --official 13.45 \
        --time "2026-12-01 11:05"
(F is then taken from put-call parity unless --F1/--F2 are given.)

Outputs (outputs/part_b/): live_log.csv (one row per snapshot), chain_<time>.csv,
fig_b1_live_strip.png, fig_b2_live_track.png (if more than one snapshot), summary.md
"""
from __future__ import annotations

import argparse
import time
from datetime import datetime, date

import numpy as np
import pandas as pd

import config
from vixlib.common import outdir, save_results, plot_style, C, md_table
from vixlib import nse
from vixlib.indiavix import (expiry_variance, india_vix, minutes_to_expiry, pick_near_next,
                             monthly_expiries, N365)

OUT = outdir("part_b")


def now_ist() -> datetime:
    try:
        from zoneinfo import ZoneInfo
        return datetime.now(ZoneInfo("Asia/Kolkata")).replace(tzinfo=None)
    except Exception:
        return datetime.now()


def usable_quotes(ch: pd.DataFrame) -> bool:
    ok = ((ch["call_bid"] > 0) & (ch["call_ask"] > 0)).sum() + ((ch["put_bid"] > 0) & (ch["put_ask"] > 0)).sum()
    return ok >= 10


def to_price_chain(ch: pd.DataFrame) -> pd.DataFrame:
    """Fallback when bid/ask are empty (market closed): use last traded prices."""
    return pd.DataFrame({"strike": ch["strike"],
                         "call_price": ch.get("call_ltp"), "put_price": ch.get("put_ltp"),
                         "call_ok": ch.get("call_ltp", pd.Series(0)).fillna(0) > 0,
                         "put_ok": ch.get("put_ltp", pd.Series(0)).fillna(0) > 0})


def forward_from_mid(ch: pd.DataFrame, R: float, T: float) -> float:
    c = ch.copy()
    c["call_price"] = (c["call_bid"] + c["call_ask"]) / 2
    c["put_price"] = (c["put_bid"] + c["put_ask"]) / 2
    if not np.isfinite(c["call_price"]).any():
        c["call_price"], c["put_price"] = c.get("call_ltp"), c.get("put_ltp")
    return nse.parity_forward(c, R, T)


def snapshot(args):
    t_now = pd.to_datetime(args.time).to_pydatetime() if args.time else now_ist()
    R1, R2 = config.R_NEAR, config.R_NEXT
    if args.csv_near:
        e1 = pd.to_datetime(args.near_expiry).date()
        e2 = pd.to_datetime(args.next_expiry).date()
        ch1, ch2 = nse.read_chain_csv(args.csv_near), nse.read_chain_csv(args.csv_next)
        fut = {}
        official, off_ts = (args.official if args.official is not None else np.nan), "manual"
    else:
        chain, meta = nse.option_chain_live(config.SYMBOL)
        exps = meta.get("expiries") or sorted(chain["expiry"].unique())
        e1, e2 = pick_near_next(t_now.date(), exps, roll_days=config.ROLL_DAYS)
        if e1 is None:
            raise RuntimeError(f"could not find near/next monthly expiries in {exps}")
        if not set([e1, e2]).issubset(set(chain["expiry"].unique())):
            chain2, _ = nse.option_chain_live(config.SYMBOL, expiries_wanted=[e1, e2])
            chain = pd.concat([chain, chain2])
        ch1 = chain[chain["expiry"] == e1].drop(columns="expiry")
        ch2 = chain[chain["expiry"] == e2].drop(columns="expiry")
        fut = nse.futures_live(config.SYMBOL)
        official, off_ts = nse.india_vix_live()
        if meta.get("timestamp"):
            try:
                t_now = pd.to_datetime(meta["timestamp"], dayfirst=True, format="mixed").to_pydatetime()
            except Exception:
                pass

    NT1, NT2 = minutes_to_expiry(t_now, e1), minutes_to_expiry(t_now, e2)
    T1, T2 = NT1 / N365, NT2 / N365
    F1 = args.F1 or fut.get(e1) or forward_from_mid(ch1, R1, T1)
    F2 = args.F2 or fut.get(e2) or forward_from_mid(ch2, R2, T2)
    f_source = "futures LTP" if (args.F1 or fut.get(e1)) else "put-call parity"

    mode = "bid/ask (white paper)"
    use1, use2 = ch1, ch2
    if not (usable_quotes(ch1) and usable_quotes(ch2)):
        mode = "last traded price (market closed - bid/ask empty)"
        use1, use2 = to_price_chain(ch1), to_price_chain(ch2)
        kw = {"knots": "otm"}
    else:
        use1 = ch1[["strike", "call_bid", "call_ask", "put_bid", "put_ask"]]
        use2 = ch2[["strike", "call_bid", "call_ask", "put_bid", "put_ask"]]
        kw = {}
    r1 = expiry_variance(use1, F1, T1, R1, **kw)
    r2 = expiry_variance(use2, F2, T2, R2, **kw)
    vix = india_vix(r1, r2, NT1, NT2)

    stamp = t_now.strftime("%Y%m%d_%H%M%S")
    pd.concat([ch1.assign(expiry=e1), ch2.assign(expiry=e2)]).to_csv(OUT / f"chain_{stamp}.csv", index=False)
    row = {"time": t_now.strftime("%Y-%m-%d %H:%M:%S"), "near_expiry": e1, "next_expiry": e2,
           "minutes_near": NT1, "minutes_next": NT2, "F1": F1, "F2": F2, "F_source": f_source,
           "K0_near": r1.K0, "K0_next": r2.K0, "sigma2_near": r1.sigma2, "sigma2_next": r2.sigma2,
           "strikes_near": r1.n_strikes, "strikes_next": r2.n_strikes,
           "spline_near": r1.n_spline, "spline_next": r2.n_spline,
           "replicated_vix": vix, "official_vix": official, "official_time": off_ts,
           "difference": vix - official if np.isfinite(official) else np.nan, "mode": mode}
    log = OUT / "live_log.csv"
    pd.DataFrame([row]).to_csv(log, mode="a", header=not log.exists(), index=False)
    print(f"[{row['time']}] near {e1} next {e2} | F1={F1:.2f} F2={F2:.2f} ({f_source}) | "
          f"replicated India VIX = {vix:.2f} | official = {official} | mode: {mode}")
    return row, r1, r2


def figures(r1, r2, row):
    plt = plot_style()
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for a, r, lab in ((ax[0], r1, f"Near month ({row['near_expiry']})"),
                      (ax[1], r2, f"Next month ({row['next_expiry']})")):
        t = r.table
        K = t["strike"]
        st_put, st_call = t.get("put_status"), t.get("call_status")
        a.semilogy(K[K <= r.K0], t.loc[K <= r.K0, "put_fit"], ".", color=C["blue"], ms=4, label="OTM put Q(K)")
        a.semilogy(K[K >= r.K0], t.loc[K >= r.K0, "call_fit"], ".", color=C["orange"], ms=4, label="OTM call Q(K)")
        sp = ((st_put == "spline") & (K < r.K0)) | ((st_call == "spline") & (K > r.K0))
        if sp.any():
            a.semilogy(K[sp], t.loc[sp, "Q"], "s", mfc="none", color=C["green"], ms=6, label="spline-filled")
        a.axvline(r.F, color=C["grey"], ls="--", lw=1)
        a.set_title(lab); a.set_xlabel("Strike"); a.set_ylabel("Mid quote (Rs, log scale)")
        a.legend(fontsize=8)
    fig.suptitle(f"Live NIFTY option strip at {row['time']}  ->  replicated India VIX "
                 f"{row['replicated_vix']:.2f} vs official {row['official_vix']}", fontsize=10)
    fig.savefig(OUT / "fig_b1_live_strip.png"); plt.close(fig)

    log = pd.read_csv(OUT / "live_log.csv", parse_dates=["time"])
    if len(log) > 1:
        fig, ax = plt.subplots(figsize=(9, 3.6))
        ax.plot(log["time"], log["official_vix"], "-o", ms=3, color=C["dark"], label="Official India VIX")
        ax.plot(log["time"], log["replicated_vix"], "-o", ms=3, color=C["red"], label="Replicated")
        ax.set_ylabel("Index"); ax.set_title("Intraday tracking: replicated vs official India VIX")
        ax.legend(); fig.autofmt_xdate()
        fig.savefig(OUT / "fig_b2_live_track.png"); plt.close(fig)
    return log


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--loop", type=int, default=1)
    p.add_argument("--every", type=int, default=60)
    p.add_argument("--csv-near"); p.add_argument("--csv-next")
    p.add_argument("--near-expiry"); p.add_argument("--next-expiry")
    p.add_argument("--F1", type=float); p.add_argument("--F2", type=float)
    p.add_argument("--official", type=float); p.add_argument("--time")
    args = p.parse_args(argv)

    row = r1 = r2 = None
    for i in range(args.loop):
        try:
            row, r1, r2 = snapshot(args)
        except Exception as e:
            print(f"snapshot failed: {e}")
        if i < args.loop - 1:
            time.sleep(args.every)
    if row is None:
        return
    try:
        log = figures(r1, r2, row)
    except Exception as e:                      # e.g. one month had too few knots
        print(f"figure failed: {e}")
        log = pd.read_csv(OUT / "live_log.csv")
    d = log.dropna(subset=["difference"])
    stats = {"n_snapshots": len(log), "last": row}
    if len(d):
        stats.update({"mean_diff": d["difference"].mean(), "mean_abs_diff": d["difference"].abs().mean(),
                      "max_abs_diff": d["difference"].abs().max()})
    md = ["# Part B - live snapshot(s)", "",
          md_table(log.tail(15)[["time", "near_expiry", "next_expiry", "F1", "F2", "replicated_vix",
                                 "official_vix", "difference", "mode"]], "{:.3f}"), "",
          *[f"- {k}: {v}" for k, v in stats.items() if k != "last"]]
    (OUT / "summary.md").write_text("\n".join(md))
    save_results("part_b_live", stats)


if __name__ == "__main__":
    main()
