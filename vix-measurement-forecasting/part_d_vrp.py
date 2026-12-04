"""
Part D -- Variance risk premium (Session 5): what VIX "costs" relative to the volatility
that is subsequently realised, for the US (VIX vs S&P 500) and India (India VIX vs NIFTY 50).

    implied variance   K_var,t  = (VIX_t / 100)^2              (risk-neutral, E^Q)
    realised variance  RV_t,t+21 = (252/21) * sum of next 21 squared daily log returns (E^P outcome)
    ex-post VRP_t      = K_var,t - RV_t,t+21
A variance-swap seller receives K_var and pays RV, so the average VRP is the average profit
of systematically selling 1-month variance swaps (before costs).

Outputs (outputs/part_d/): vrp_stats.csv, summary.md, fig_d1_implied_vs_realised.png,
fig_d2_short_varswap.png
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from vixlib.common import outdir, save_results, plot_style, C, md_table
from vixlib.market import yahoo

OUT = outdir("part_d")
H = 21


def newey_west_ols(y, x, lags=H):
    X = np.column_stack([np.ones(len(x)), x])
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    u = y - X @ beta
    XtX_inv = np.linalg.inv(X.T @ X)
    S = (X * u[:, None]).T @ (X * u[:, None])
    for l in range(1, lags + 1):
        w = 1 - l / (lags + 1)
        G = (X[l:] * u[l:, None]).T @ (X[:-l] * u[:-l, None])
        S += w * (G + G.T)
    V = XtX_inv @ S @ XtX_inv
    se = np.sqrt(np.diag(V))
    return beta, se


def build(vix_t, idx_t, name, start):
    px = yahoo([vix_t, idx_t], start=start)
    px = px.dropna()
    px = px[(px[vix_t] > 1) & (px[vix_t] < 150) & (px[idx_t] > 0)]     # drop bad prints
    r = np.log(px[idx_t]).diff()
    rv_fwd = (r ** 2).rolling(H).sum().shift(-H) * 252 / H       # realised over t+1..t+21
    df = pd.DataFrame({"iv": px[vix_t], "k_var": (px[vix_t] / 100) ** 2, "rv": rv_fwd}).dropna()
    df["rvol"] = 100 * np.sqrt(df["rv"])
    df["vrp_var"] = df["k_var"] - df["rv"]
    df["vrp_vol"] = df["iv"] - df["rvol"]
    # short variance swap, vega notional 1 (per vol point), monthly non-overlapping
    m = df.iloc[::H].copy()
    m["pnl"] = (m["iv"] ** 2 - m["rvol"] ** 2) / (2 * m["iv"])
    beta, se = newey_west_ols(df["rv"].to_numpy(), df["k_var"].to_numpy())
    st = {"market": name, "start": df.index.min().date(), "end": df.index.max().date(), "days": len(df),
          "mean_implied_vol": df["iv"].mean(), "mean_realised_vol": df["rvol"].mean(),
          "mean_vrp_vol_pts": df["vrp_vol"].mean(), "median_vrp_vol_pts": df["vrp_vol"].median(),
          "mean_vrp_variance": df["vrp_var"].mean(),
          "share_vrp_positive": float((df["vrp_var"] > 0).mean()),
          "sqrt_mean_implied_var": 100 * np.sqrt(df["k_var"].mean()),
          "convexity_gap_implied": 100 * np.sqrt(df["k_var"].mean()) - df["iv"].mean(),
          "short_varswap_months": len(m), "short_varswap_mean_pnl": m["pnl"].mean(),
          "short_varswap_hit_rate": float((m["pnl"] > 0).mean()),
          "short_varswap_worst": m["pnl"].min(),
          "short_varswap_worst_date": m["pnl"].idxmin().date(),
          "mz_slope_rv_on_kvar": beta[1], "mz_slope_se_nw": se[1], "mz_intercept": beta[0]}
    return df, m, st


def main():
    us, us_m, s_us = build("^VIX", "^GSPC", "United States (VIX vs S&P 500)", "1990-01-01")
    ind, in_m, s_in = build("^INDIAVIX", "^NSEI", "India (India VIX vs NIFTY 50)", "2008-03-01")
    st = pd.DataFrame([s_us, s_in]).set_index("market")
    st.T.to_csv(OUT / "vrp_stats.csv")

    plt = plot_style()
    fig, ax = plt.subplots(2, 1, figsize=(10, 6.2))
    for a, df, nm in ((ax[0], us, "US: VIX vs realised S&P 500 vol (next 21 days)"),
                      (ax[1], ind, "India: India VIX vs realised NIFTY 50 vol (next 21 days)")):
        a.plot(df.index, df["iv"], color=C["red"], lw=0.9, label="Implied (VIX)")
        a.plot(df.index, df["rvol"], color=C["blue"], lw=0.8, alpha=0.8, label="Subsequently realised")
        a.set_ylabel("Vol (%)"); a.set_title(nm); a.legend(fontsize=8, loc="upper left")
    fig.tight_layout(); fig.savefig(OUT / "fig_d1_implied_vs_realised.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.plot(us_m.index, us_m["pnl"].cumsum(), color=C["red"], label="US (S&P 500 variance)")
    ax.plot(in_m.index, in_m["pnl"].cumsum(), color=C["orange"], label="India (NIFTY variance)")
    ax.axhline(0, color=C["grey"], lw=0.8)
    ax.set_ylabel("Cumulative P&L (vol points, vega notional 1)")
    ax.set_title("Selling 1-month variance swaps at the VIX level: earns the VRP, loses in crashes")
    ax.legend()
    fig.savefig(OUT / "fig_d2_short_varswap.png"); plt.close(fig)

    md = ["# Part D - Variance risk premium", "", md_table(st.T.reset_index().rename(columns={"index": "statistic"}), "{:.4f}")]
    (OUT / "summary.md").write_text("\n".join(md))
    print("\n".join(md))
    save_results("part_d_vrp", {"us": s_us, "india": s_in})


if __name__ == "__main__":
    main()
