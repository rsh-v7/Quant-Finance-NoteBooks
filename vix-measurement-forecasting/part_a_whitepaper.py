"""
Part A -- Replicate the NSE India VIX White Paper worked example (expected India VIX = 26.66).

Inputs are the order-book extracts printed in the white paper (sections 4.1, 4.2 and 4.3).
Outputs (outputs/part_a/):
    near_month_table.csv, next_month_table.csv   strike-by-strike Q(K) and contributions
    spline_coefficients.csv                      a_j, b_j, c_j, d_j for the put spline
    summary.md                                   paper value vs replicated value
    fig_a1_spline.png, fig_a2_contributions.png, fig_a3_interpolation.png
No internet needed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from vixlib.common import outdir, save_results, plot_style, C, md_table
from vixlib.indiavix import (expiry_variance, interpolate_30d, india_vix, spline_coefficients,
                             N365, N30)

OUT = outdir("part_a")

# ---------------- white paper inputs ----------------
strikes_near = np.arange(3800, 5800, 100)
near = pd.DataFrame({
    "strike": strikes_near,
    "call_bid": [1290.10, 1192.95, 1103.00, 1005.00, 894.95, 800.00, 696.15, 601.25, 500.70, 410.00,
                 316.00, 226.00, 144.50, 79.00, 34.75, 11.50, 3.60, 1.70, 1.00, 0.70],
    "call_ask": [1314.25, 1212.80, 1107.95, 1017.10, 913.90, 809.95, 709.50, 609.55, 520.00, 416.55,
                 321.05, 228.00, 145.00, 79.10, 35.00, 11.55, 3.65, 1.95, 1.35, 1.00],
    "put_bid": [0.40, 0.35, 0.70, 0.80, 1.00, 1.20, 1.90, 3.30, 4.45, 7.70,
                13.20, 22.50, 40.40, 74.40, 129.00, 200.55, 286.00, 340.00, 481.00, 577.35],
    "put_ask": [0.50, 0.80, 0.85, 1.10, 1.20, 1.70, 2.00, 3.45, 4.50, 8.00,
                13.40, 22.65, 40.50, 74.50, 129.95, 206.00, 307.00, 396.00, 507.35, 606.65],
})
strikes_next = np.arange(4000, 5800, 100)
nxt = pd.DataFrame({
    "strike": strikes_next,
    "call_bid": [1100.15, 1006.25, 905.15, 809.15, 713.10, 615.70, 526.80, 444.35, 366.60, 300.00,
                 231.00, 171.10, 120.05, 79.60, 48.10, 29.00, 15.90, 9.15],
    "call_ask": [1110.00, 1026.90, 931.15, 844.75, 732.85, 668.35, 572.05, 464.15, 408.60, 307.30,
                 232.00, 171.50, 121.80, 80.50, 48.50, 32.00, 19.85, 9.75],
    "put_bid": [5.90, 7.15, 10.00, 13.55, 18.00, 22.35, 32.00, 41.00, 61.50, 84.55,
                116.00, 156.00, 203.00, 252.85, 322.45, 405.00, 477.85, 575.25],
    "put_ask": [6.50, 8.50, 10.70, 14.00, 18.75, 25.00, 33.30, 45.00, 62.00, 86.50,
                117.00, 158.00, 209.35, 265.00, 345.65, 437.10, 509.00, 609.00],
})
F1, F2 = 5129.0, 5115.0
R1, R2 = 0.0390, 0.0465
NT1 = 510 + 930 + 8 * 1440      # 12,960 minutes  (paper: 11520 = 8 full days)
NT2 = 510 + 930 + 36 * 1440     # 53,280 minutes
PAPER = {"sigma2_near": 0.072979, "sigma2_next": 0.070942, "india_vix": 26.66,
         "sum_near": 0.000916, "sum_next": 0.003600,
         "spline_3900": 0.60, "spline_4100": 0.96, "spline_4300": 1.23, "T1": 0.02466, "T2": 0.10137}


def main():
    T1, T2 = NT1 / N365, NT2 / N365
    r1 = expiry_variance(near, F1, T1, R1)
    r2 = expiry_variance(nxt, F2, T2, R2)
    vix = india_vix(r1, r2, NT1, NT2)
    w1 = (NT2 - N30) / (NT2 - NT1)

    t1 = r1.table
    fits = {int(k): float(v) for k, v in zip(t1["strike"], t1["put_fit"]) if k in (3900, 4100, 4300)}
    dropped_calls = t1.loc[t1["call_status"] == "dropped", "strike"].astype(int).tolist()

    # spline coefficients in the paper's notation (put knots of the near month)
    knots = t1.loc[t1["put_ok"], ["strike", "put_mid"]]
    coef = spline_coefficients(knots["strike"], knots["put_mid"])
    coef.to_csv(OUT / "spline_coefficients.csv", index=False)

    for name, r in (("near_month", r1), ("next_month", r2)):
        cols = ["strike", "call_mid", "call_spread", "call_ok", "call_status",
                "put_mid", "put_spread", "put_ok", "put_status", "Q"]
        tab = r.table[cols].merge(r.contrib[["strike", "dK", "contribution"]], on="strike", how="left")
        tab.to_csv(OUT / f"{name}_table.csv", index=False)

    # sensitivity of the index to the interest-rate input (MIBOR) and to the spline step
    sens = {}
    for bp in (-100, 100):
        a = expiry_variance(near, F1, T1, R1 + bp / 1e4)
        b = expiry_variance(nxt, F2, T2, R2 + bp / 1e4)
        sens[f"R_{bp:+d}bp"] = india_vix(a, b, NT1, NT2) - vix
    # what if the bad quotes were simply used as they are (no 30% filter / spline)?
    a = expiry_variance(near, F1, T1, R1, spread_cut=10.0)
    b = expiry_variance(nxt, F2, T2, R2, spread_cut=10.0)
    sens["no_spread_filter"] = india_vix(a, b, NT1, NT2) - vix

    # The paper rounds every per-strike contribution to 6 decimals, adds the rounded numbers
    # (0.000916, 0.003600) and uses T rounded to 5 decimals. Doing the same isolates rounding
    # as the only source of the small gap between full precision and the published 26.66.
    sum1r = r1.contrib["contribution"].round(6).sum()
    sum2r = r2.contrib["contribution"].round(6).sum()
    T1r, T2r = round(T1, 5), round(T2, 5)
    s1r = 2 / T1r * sum1r - (F1 / r1.K0 - 1) ** 2 / T1r
    s2r = 2 / T2r * sum2r - (F2 / r2.K0 - 1) ** 2 / T2r
    vix_rounded = 100 * np.sqrt(interpolate_30d(s1r, NT1, s2r, NT2))

    rows = [
        ("T1 (years)", PAPER["T1"], T1), ("T2 (years)", PAPER["T2"], T2),
        ("K0 near / next", 5100, r1.K0),
        ("Put 3900 spline fit", PAPER["spline_3900"], fits[3900]),
        ("Put 4100 spline fit", PAPER["spline_4100"], fits[4100]),
        ("Put 4300 spline fit", PAPER["spline_4300"], fits[4300]),
        ("Sum dK/K^2 e^RT Q, near", PAPER["sum_near"], r1.sum_contrib),
        ("Sum dK/K^2 e^RT Q, next", PAPER["sum_next"], r2.sum_contrib),
        ("sigma^2 near", PAPER["sigma2_near"], r1.sigma2),
        ("sigma^2 next", PAPER["sigma2_next"], r2.sigma2),
        ("Weight on near month", 0.25, w1),
        ("India VIX (full precision)", PAPER["india_vix"], vix),
        ("sigma^2 near, rounded sum", PAPER["sigma2_near"], s1r),
        ("sigma^2 next, rounded sum", PAPER["sigma2_next"], s2r),
        ("India VIX (paper's rounding)", PAPER["india_vix"], vix_rounded),
    ]
    summ = pd.DataFrame(rows, columns=["Quantity", "White paper", "Replication"])
    summ["Difference"] = summ["Replication"] - summ["White paper"]
    summ.to_csv(OUT / "summary.csv", index=False)
    md = ["# Part A - White paper worked example", "", md_table(summ, "{:.6f}"), "",
          f"Call strikes dropped (outside knot range): {dropped_calls}", "",
          "Sensitivity of India VIX (index points):",
          *[f"- {k}: {v:+.4f}" for k, v in sens.items()]]
    (OUT / "summary.md").write_text("\n".join(md))
    print("\n".join(md))

    # ---------------- figures ----------------
    plt = plot_style()
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    pk = t1["put_ok"]
    ax[0].plot(t1.loc[pk, "strike"], t1.loc[pk, "put_mid"], "o", color=C["blue"], label="Put mid (knot)")
    xs = np.linspace(3800, 4500, 300)
    from scipy.interpolate import CubicSpline
    cs = CubicSpline(knots["strike"], knots["put_mid"], bc_type="natural")
    ax[0].plot(xs, cs(xs), "-", color=C["blue"], lw=1, alpha=0.6, label="Natural cubic spline")
    bad = t1["put_status"] == "spline"
    ax[0].plot(t1.loc[bad, "strike"], t1.loc[bad, "put_mid"], "x", color=C["red"], ms=8,
               label="Rejected quote (spread > 30%)")
    ax[0].plot(t1.loc[bad, "strike"], t1.loc[bad, "put_fit"], "s", color=C["green"], ms=6,
               label="Spline-fitted value")
    ax[0].set_xlim(3750, 4550); ax[0].set_ylim(0, 4)
    ax[0].set_xlabel("Strike"); ax[0].set_ylabel("Put mid quote (Rs)")
    ax[0].set_title("Near-month puts: rejected quotes re-priced by spline")
    ax[0].legend(fontsize=8)
    ck = t1["call_ok"]
    ax[1].plot(t1.loc[ck, "strike"], t1.loc[ck, "call_mid"], "o", color=C["orange"], label="Call mid (knot)")
    ax[1].plot(t1.loc[~ck, "strike"], t1.loc[~ck, "call_mid"], "x", color=C["red"], ms=8,
               label="5700: outside knot range -> dropped")
    ax[1].set_xlim(5250, 5750); ax[1].set_ylim(0, 15)
    ax[1].set_xlabel("Strike"); ax[1].set_ylabel("Call mid quote (Rs)")
    ax[1].set_title("Near-month calls: far wing")
    ax[1].legend(fontsize=8)
    fig.savefig(OUT / "fig_a1_spline.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 3.6))
    for r, col, lab in ((r1, C["blue"], "Near month"), (r2, C["orange"], "Next month")):
        ax.bar(r.contrib["strike"] + (-18 if lab == "Near month" else 18),
               r.contrib["contribution"] * 1e4, width=34, color=col, label=lab)
    ax.axvline(5100, color=C["grey"], ls="--", lw=1)
    ax.text(5110, ax.get_ylim()[1] * 0.92, "K0 = 5100", fontsize=8, color=C["grey"])
    ax.set_xlabel("Strike"); ax.set_ylabel(r"$\Delta K/K^2\,e^{RT}Q(K)$  ($\times 10^{-4}$)")
    ax.set_title("Where the variance comes from: contribution of each strike")
    ax.legend()
    fig.savefig(OUT / "fig_a2_contributions.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    vol1, vol2 = 100 * np.sqrt(r1.sigma2), 100 * np.sqrt(r2.sigma2)
    ax.plot([NT1 / 1440, NT2 / 1440], [vol1, vol2], "o-", color=C["grey"])
    ax.plot([30], [vix], "D", color=C["red"], ms=9)
    ax.annotate(f"Near: {vol1:.2f}%\n(9 days)", (NT1 / 1440, vol1), textcoords="offset points", xytext=(8, 4), fontsize=8)
    ax.annotate(f"Next: {vol2:.2f}%\n(37 days)", (NT2 / 1440, vol2), textcoords="offset points", xytext=(-55, 6), fontsize=8)
    ax.annotate(f"India VIX = {vix:.2f}\n(30 days; weights {w1:.0%}/{1 - w1:.0%})", (30, vix),
                textcoords="offset points", xytext=(-40, -38), fontsize=8, color=C["red"])
    ax.set_xlabel("Days to expiry"); ax.set_ylabel("Implied vol (%)")
    ax.set_title("Interpolating to a constant 30-day horizon")
    fig.savefig(OUT / "fig_a3_interpolation.png"); plt.close(fig)

    save_results("part_a_whitepaper", {
        "paper": PAPER,
        "replicated": {"T1": T1, "T2": T2, "K0": r1.K0, "spline_fits": fits,
                       "sum_near": r1.sum_contrib, "sum_next": r2.sum_contrib,
                       "sigma2_near": r1.sigma2, "sigma2_next": r2.sigma2,
                       "weight_near": w1, "india_vix": vix, "india_vix_paper_rounding": vix_rounded,
                       "sigma2_near_rounded": s1r, "sigma2_next_rounded": s2r,
                       "dropped_call_strikes": dropped_calls},
        "sensitivity": sens,
    })
    return vix


if __name__ == "__main__":
    main()
