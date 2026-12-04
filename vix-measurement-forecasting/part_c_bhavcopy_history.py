"""
Part C -- Daily (end-of-day) India VIX rebuilt from NSE F&O bhavcopies, compared with the
official India VIX close.

For every trading day:
    near/next monthly expiry (roll with <= 3 trading days left)  ->  option chain at the close
    F = NIFTY futures close of the same expiry   (fallback: put-call parity)
    T = minutes from 15:30 today to 15:30 on expiry day
    white-paper sigma^2 for each expiry  ->  30-day interpolation  ->  India VIX

Bhavcopies carry closing prices, not bid/ask, so the 30%-spread test cannot be applied.
The analogue used here: a close is 'appropriate' only if the contract traded that day
(volume > 0); untraded strikes inside the traded range are spline-filled, outside dropped.
A robustness run uses NSE settlement prices instead.

    python part_c_bhavcopy_history.py                          # window from config.py
    python part_c_bhavcopy_history.py --start 2026-06-01 --end 2026-11-27
    python part_c_bhavcopy_history.py --no-stress              # skip the 2020 window

Outputs (outputs/part_c/): daily_replication.csv, stats.csv, summary.md,
fig_c1_track.png, fig_c2_scatter.png, fig_c3_error_vs_dte.png, (stress) fig_c4_covid.png
"""
from __future__ import annotations

import argparse
from datetime import date, datetime, time as dtime, timedelta

import numpy as np
import pandas as pd

import config
from vixlib.common import outdir, save_results, plot_style, C, md_table
from vixlib import nse
from vixlib.indiavix import (expiry_variance, india_vix, minutes_to_expiry, pick_near_next,
                             trading_days_left, N365)

OUT = outdir("part_c")


def replicate_day(day: pd.DataFrame, d: date, price="close", knots="otm"):
    exps = sorted(day.loc[day["kind"] == "OPT", "expiry"].unique())
    e1, e2 = pick_near_next(d, exps, roll_days=config.ROLL_DAYS)
    if e1 is None:
        return None
    now = datetime.combine(d, dtime(15, 30))
    NT1, NT2 = minutes_to_expiry(now, e1), minutes_to_expiry(now, e2)
    T1, T2 = NT1 / N365, NT2 / N365
    ch1, ch2 = nse.chain_from_bhav(day, e1, price), nse.chain_from_bhav(day, e2, price)
    fsrc = "futures"
    F1, F2 = nse.futures_price(day, e1), nse.futures_price(day, e2)
    if not np.isfinite(F1):
        F1, fsrc = nse.parity_forward(ch1, config.R_NEAR, T1), "parity"
    if not np.isfinite(F2):
        F2, fsrc = nse.parity_forward(ch2, config.R_NEXT, T2), "parity"
    r1 = expiry_variance(ch1, F1, T1, config.R_NEAR, knots=knots)
    r2 = expiry_variance(ch2, F2, T2, config.R_NEXT, knots=knots)
    return {"date": pd.Timestamp(d), "near_expiry": e1, "next_expiry": e2,
            "dte_near": NT1 / 1440, "dte_next": NT2 / 1440,
            "tdays_left_near": trading_days_left(d, e1),
            "F1": F1, "F2": F2, "F_source": fsrc, "K0_near": r1.K0, "K0_next": r2.K0,
            "vol_near": 100 * np.sqrt(r1.sigma2) if r1.sigma2 > 0 else np.nan,
            "vol_next": 100 * np.sqrt(r2.sigma2) if r2.sigma2 > 0 else np.nan,
            "strikes_near": r1.n_strikes, "strikes_next": r2.n_strikes,
            "spline_near": r1.n_spline, "spline_next": r2.n_spline,
            "replicated": india_vix(r1, r2, NT1, NT2)}


def run_window(start: date, end: date, label: str):
    rows, rows_settle, rows_all = [], [], []
    d = start
    print(f"Downloading NSE bhavcopies {start} .. {end} ({label})")
    while d <= end:
        day = nse.bhavcopy(d)
        if day is not None and len(day):
            try:
                r = replicate_day(day, d, "close", "otm")
                if r:
                    rows.append(r)
                    rs = replicate_day(day, d, "settle", "all")
                    ra = replicate_day(day, d, "close", "all")
                    rows_settle.append({"date": r["date"], "replicated_settle": rs["replicated"] if rs else np.nan})
                    rows_all.append({"date": r["date"], "replicated_allknots": ra["replicated"] if ra else np.nan})
                    print(f"  {d}  near {r['near_expiry']}  next {r['next_expiry']}  "
                          f"replicated {r['replicated']:.2f}")
            except Exception as e:
                print(f"  {d}: replication failed ({e})")
        d += timedelta(days=1)
    if not rows:
        return None
    df = pd.DataFrame(rows).set_index("date")
    df = df.join(pd.DataFrame(rows_settle).set_index("date")).join(pd.DataFrame(rows_all).set_index("date"))
    off = nse.india_vix_history(start, end)
    off.index = pd.to_datetime(off.index).normalize()
    df["official"] = off.reindex(df.index)
    df["error"] = df["replicated"] - df["official"]
    df["window"] = label
    return df


def stats_for(df: pd.DataFrame, col: str) -> dict:
    d = df[[col, "official"]].dropna()
    if len(d) < 3:
        return {"n": len(d)}
    e = d[col] - d["official"]
    b = np.polyfit(d["official"], d[col], 1)
    return {"n": len(d), "mean_official": d["official"].mean(), "mean_replicated": d[col].mean(),
            "mean_error": e.mean(), "mae": e.abs().mean(), "rmse": float(np.sqrt((e ** 2).mean())),
            "max_abs_error": e.abs().max(), "corr_levels": d[col].corr(d["official"]),
            "corr_daily_changes": d[col].diff().corr(d["official"].diff()),
            "slope": b[0], "intercept": b[1],
            "pct_within_0.5": float((e.abs() <= 0.5).mean()), "pct_within_1": float((e.abs() <= 1).mean())}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--start", default=config.HIST_START)
    p.add_argument("--end", default=config.HIST_END)
    p.add_argument("--no-stress", action="store_true")
    a = p.parse_args(argv)
    start = pd.to_datetime(a.start).date()
    end = pd.to_datetime(a.end).date() if a.end else date.today() - timedelta(days=1)

    frames = []
    main_df = run_window(start, end, "recent")
    if main_df is not None:
        frames.append(main_df)
    if config.STRESS_START and not a.no_stress:
        s = run_window(pd.to_datetime(config.STRESS_START).date(), pd.to_datetime(config.STRESS_END).date(), "covid_2020")
        if s is not None:
            frames.append(s)
    if not frames:
        print("No data replicated - check your internet connection / NSE access.")
        return
    alldf = pd.concat(frames)
    alldf.to_csv(OUT / "daily_replication.csv")

    stats = {}
    for w, g in alldf.groupby("window"):
        stats[f"{w}|close_otm_knots(main)"] = stats_for(g, "replicated")
        stats[f"{w}|close_all_knots"] = stats_for(g, "replicated_allknots")
        stats[f"{w}|settlement_prices"] = stats_for(g, "replicated_settle")
        roll = g[g["tdays_left_near"] <= config.ROLL_DAYS + 2]
        stats[f"{w}|main_excluding_roll_week"] = stats_for(g.drop(roll.index), "replicated")
    st = pd.DataFrame(stats).T
    st.to_csv(OUT / "stats.csv")

    plt = plot_style()
    for w, g in alldf.groupby("window"):
        fig, ax = plt.subplots(2, 1, figsize=(10, 5.2), sharex=True, gridspec_kw={"height_ratios": [3, 1.2]})
        ax[0].plot(g.index, g["official"], color=C["dark"], lw=1.6, label="Official India VIX (close)")
        ax[0].plot(g.index, g["replicated"], color=C["red"], lw=1.1, label="Replicated from bhavcopy (close prices)")
        ax[0].plot(g.index, g["replicated_settle"], color=C["blue"], lw=0.8, alpha=0.6, ls="--",
                   label="Replicated (settlement prices)")
        for e in sorted(set(g["near_expiry"])):
            if g.index.min() <= pd.Timestamp(e) <= g.index.max():
                ax[0].axvline(pd.Timestamp(e), color=C["grey"], lw=0.5, alpha=0.4)
        ax[0].set_ylabel("Index"); ax[0].legend(fontsize=8)
        ax[0].set_title(f"India VIX: official vs replicated ({w.replace('_', ' ')})")
        ax[1].bar(g.index, g["error"], color=np.where(g["error"] > 0, C["red"], C["blue"]), width=1.0)
        ax[1].axhline(0, color=C["grey"], lw=0.8)
        ax[1].set_ylabel("Error (pts)")
        name = "fig_c1_track.png" if w == "recent" else "fig_c4_covid.png"
        fig.savefig(OUT / name); plt.close(fig)

    g = alldf.dropna(subset=["official", "replicated"])
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for w, gg in g.groupby("window"):
        ax[0].scatter(gg["official"], gg["replicated"], s=10, alpha=0.7,
                      color=C["red"] if w == "recent" else C["purple"], label=w)
    lim = [g[["official", "replicated"]].min().min() * 0.95, g[["official", "replicated"]].max().max() * 1.05]
    ax[0].plot(lim, lim, color=C["grey"], ls="--", lw=1)
    ax[0].set_xlabel("Official India VIX"); ax[0].set_ylabel("Replicated"); ax[0].legend(fontsize=8)
    ax[0].set_title("Levels")
    ax[1].scatter(g["official"].diff(), g["replicated"].diff(), s=10, alpha=0.7, color=C["teal"])
    ax[1].axline((0, 0), slope=1, color=C["grey"], ls="--", lw=1)
    ax[1].set_xlabel("Daily change, official"); ax[1].set_ylabel("Daily change, replicated")
    ax[1].set_title("Daily changes")
    fig.savefig(OUT / "fig_c2_scatter.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.scatter(g["tdays_left_near"], g["error"], s=12, alpha=0.6, color=C["blue"])
    ax.axhline(0, color=C["grey"], lw=0.8)
    ax.set_xlabel("Trading days left to near-month expiry"); ax.set_ylabel("Replicated - official")
    ax.set_title("Tracking error across the expiry cycle")
    fig.savefig(OUT / "fig_c3_error_vs_dte.png"); plt.close(fig)

    md = ["# Part C - EOD replication from bhavcopy", "",
          md_table(st.reset_index().rename(columns={"index": "window|spec"}), "{:.3f}"), ""]
    (OUT / "summary.md").write_text("\n".join(md))
    print("\n".join(md))
    save_results("part_c_bhavcopy", {"windows": {w: [str(g.index.min().date()), str(g.index.max().date())]
                                                 for w, g in alldf.groupby("window")}, "stats": stats})


if __name__ == "__main__":
    main()
