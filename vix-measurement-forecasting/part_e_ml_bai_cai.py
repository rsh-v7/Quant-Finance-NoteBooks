"""
Part E -- Replication of Bai & Cai (2025), "Predicting VIX with adaptive machine learning",
Quantitative Finance, with free data, plus an out-of-sample extension to the present.

Design (paper section 3):
  target      y_t = 1 if VIX_{t+1} > VIX_t else 0 (next-day direction)
  features    ~200 free proxies for the paper's 14 Bloomberg variable groups (vixlib/features.py)
  models      NB, LR, DT, RF, AB (AdaBoost), MLP, ENS (soft vote of the six)  + HAR benchmark
  step 1      grid search + 5-fold blocked CV (Bergmeir et al. 2018) on 3,600 obs to end-2009,
              balanced sample (equal up / down days)
  step 2      out-of-sample validation on the last 400 obs of 2009
  step 3      closed loop 2010 -> today: retrain on the latest 3,600 obs whenever the rolling
              error rate over the last 120 days exceeds 42.5 % (and >= 120 days since last fit)
  evaluation  correct ratio, information coefficient (2*acc-1), timing ratio (TPR+TNR-1),
              Harvey-Leybourne-Newbold modified Diebold-Mariano test vs HAR, simulated
              long/short VIX strategy (paper), and a tradable check with the VIXY ETF.
Paper sample = 2010-2020; 2021-today is a genuine out-of-sample extension.

    python part_e_ml_bai_cai.py            # full grids (slow: roughly 30-60 min on a laptop)
    python part_e_ml_bai_cai.py --fast     # small grids (roughly 10-20 min)

Outputs (outputs/part_e/): predictions.csv, metrics.csv, metrics_by_year.csv, retrains.csv,
validation.csv, feature_importance.csv, strategy.csv, next_day_signal.csv, summary.md, figures.
"""
from __future__ import annotations

import argparse
import os
import time
import warnings

# silence library warnings in the main process AND in the parallel worker processes
os.environ.setdefault("PYTHONWARNINGS", "ignore")

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

import sklearn
import config
from vixlib.common import outdir, save_results, plot_style, C, md_table
from vixlib.features import build_features, feature_group
from vixlib.market import yahoo, fred_missing

warnings.filterwarnings("ignore")
_SK = tuple(int(x) for x in sklearn.__version__.split(".")[:2])
OUT = outdir("part_e")
RS = config.RANDOM_STATE
MODELS = ["NB", "LR", "DT", "RF", "AB", "MLP", "ENS"]


# ---------------------------------------------------------------------------------
# models and grids
# ---------------------------------------------------------------------------------
def model_grid(name: str, fast: bool):
    sc = ("scale", StandardScaler())
    if name == "NB":
        return Pipeline([sc, ("m", GaussianNB())]), {"m__var_smoothing": [1e-9, 1e-6, 1e-3]}
    if name == "LR":
        return (Pipeline([sc, ("m", LogisticRegression(max_iter=3000))]),
                {"m__C": [0.01, 0.1] if fast else [0.001, 0.01, 0.1, 1.0]})
    if name == "DT":
        g = ({"m__max_depth": [3, 5], "m__min_samples_leaf": [50]} if fast else
             {"m__max_depth": [2, 3, 4, 6], "m__min_samples_leaf": [25, 100], "m__max_leaf_nodes": [None, 12]})
        return Pipeline([("m", DecisionTreeClassifier(random_state=RS))]), g
    if name == "RF":
        g = ({"m__n_estimators": [150], "m__max_depth": [4, 8], "m__min_samples_leaf": [50]} if fast else
             {"m__n_estimators": [200], "m__max_depth": [4, 8], "m__min_samples_leaf": [25, 100]})
        return Pipeline([("m", RandomForestClassifier(max_features="sqrt", n_jobs=1, random_state=RS))]), g
    if name == "AB":
        base = DecisionTreeClassifier(max_depth=1, random_state=RS)
        g = ({"m__n_estimators": [150], "m__learning_rate": [0.1, 0.3]} if fast else
             {"m__estimator__max_depth": [1, 2], "m__n_estimators": [100, 300], "m__learning_rate": [0.05, 0.3]})
        kw = {"algorithm": "SAMME"} if _SK < (1, 6) else {}     # SAMME.R deprecated in 1.4, removed later
        return Pipeline([("m", AdaBoostClassifier(estimator=base, random_state=RS, **kw))]), g
    if name == "MLP":
        g = ({"m__hidden_layer_sizes": [(64, 32)], "m__alpha": [1e-3, 1e-2]} if fast else
             {"m__hidden_layer_sizes": [(64, 32), (128, 64, 32)], "m__alpha": [1e-4, 3.5e-2]})
        return (Pipeline([sc, ("m", MLPClassifier(learning_rate_init=1e-3, early_stopping=True, max_iter=200,
                                                  batch_size=128, random_state=RS))]), g)
    raise ValueError(name)


def balanced_rows(y: np.ndarray, seed: int) -> np.ndarray:
    """Indices of a balanced sample (equal up/down) by undersampling the majority class,
    kept in time order so blocked CV still respects chronology."""
    rng = np.random.default_rng(seed)
    up, dn = np.where(y == 1)[0], np.where(y == 0)[0]
    n = min(len(up), len(dn))
    keep = np.concatenate([rng.choice(up, n, replace=False), rng.choice(dn, n, replace=False)])
    return np.sort(keep)


class Trainer:
    def __init__(self, fast: bool, balanced: bool, folds: int):
        self.fast, self.balanced, self.folds = fast, balanced, folds
        self.best_params = {}          # from the initial (2009) tuning, reused by ENS
        self.importances = {}          # feature importances of every fitted tree model

    def fit(self, name, X, y, seed=0):
        rows = balanced_rows(y, RS + seed) if self.balanced else np.arange(len(y))
        Xb, yb = X[rows], y[rows]
        cv = KFold(n_splits=self.folds, shuffle=False)
        if name == "ENS":
            ests = []
            for b in MODELS[:-1]:
                est, _ = model_grid(b, self.fast)
                est.set_params(**self.best_params.get(b, {}))
                ests.append((b, est))
            m = VotingClassifier(ests, voting="soft", n_jobs=-1)
            m.fit(Xb, yb)
            return m, {"cv_acc": np.nan, "train_acc": m.score(Xb, yb), "params": "soft vote"}
        est, grid = model_grid(name, self.fast)
        gs = GridSearchCV(est, grid, cv=cv, scoring="accuracy", n_jobs=-1, refit=True)
        gs.fit(Xb, yb)
        if name in ("AB", "RF", "DT"):
            self.importances.setdefault(name, []).append(gs.best_estimator_.named_steps["m"].feature_importances_)
        return gs.best_estimator_, {"cv_acc": gs.best_score_, "train_acc": gs.best_estimator_.score(Xb, yb),
                                    "params": gs.best_params_}


# ---------------------------------------------------------------------------------
# HAR benchmark
# ---------------------------------------------------------------------------------
def har_direction(vix: pd.Series, test_start_pos: int, window=4000) -> pd.Series:
    d, w, m = vix, vix.rolling(5).mean(), vix.rolling(22).mean()
    Z = np.column_stack([np.ones(len(vix)), d, w, m])
    ynext = vix.shift(-1).to_numpy()
    out = np.full(len(vix), np.nan)
    for i in range(test_start_pos, len(vix)):
        lo = max(22, i - window)
        Zi, yi = Z[lo:i], ynext[lo:i]           # rows lo..i-1 have known targets at close i
        ok = np.isfinite(yi) & np.isfinite(Zi).all(1)
        beta = np.linalg.lstsq(Zi[ok], yi[ok], rcond=None)[0]
        out[i] = float(Z[i] @ beta > vix.iloc[i])
    return pd.Series(out, index=vix.index)


# ---------------------------------------------------------------------------------
# closed-loop implementation
# ---------------------------------------------------------------------------------
def closed_loop(name, trainer, X, y, t0, init_model, log, dates=None):
    """Predict from t0 to the end, retraining on the rule. Returns (pred, proba, n_retrains)."""
    n = len(X)
    pred = np.full(n, np.nan)
    proba = np.full(n, np.nan)
    model, fit_at = init_model, t0
    k = 0
    while True:
        P = model.predict_proba(X[fit_at:])[:, 1]
        pred[fit_at:] = (P > 0.5).astype(float)
        proba[fit_at:] = P
        err = (pred != y).astype(float)
        err[~np.isfinite(y)] = np.nan
        nxt = None
        W = config.MIN_DAYS_BEFORE_RETRAIN
        for i in range(fit_at + W, n):
            e = err[i - W:i]                        # outcomes known at close of day i
            if np.isfinite(e).all() and e.mean() > config.RETRAIN_ERROR:
                nxt = i
                break
        if nxt is None:
            break
        k += 1
        lo = max(0, nxt - config.TRAIN_WINDOW)
        tic = time.time()
        model, info = trainer.fit(name, X[lo:nxt], y[lo:nxt], seed=k)
        log.append({"model": name, "retrain_no": k, "retrain_index": nxt, "train_from": lo, "train_to": nxt - 1,
                    "rolling_error_trigger": float(err[nxt - W:nxt].mean()), "cv_acc": info["cv_acc"],
                    "params": str(info["params"]), "seconds": time.time() - tic})
        when = dates[nxt].date() if dates is not None else nxt
        print(f"    {name} retrain #{k} at {when} (rolling 120-day error {err[nxt - W:nxt].mean():.3f}, "
              f"{time.time() - tic:.0f}s)", flush=True)
        fit_at = nxt
    return pred, proba, k, model


# ---------------------------------------------------------------------------------
# evaluation
# ---------------------------------------------------------------------------------
def classification_stats(p, y):
    ok = np.isfinite(p) & np.isfinite(y)
    p, y = p[ok], y[ok]
    if len(p) == 0:
        return {"n": 0, "correct_ratio": np.nan, "info_coef": np.nan, "timing_ratio": np.nan,
                "tpr": np.nan, "tnr": np.nan, "share_pred_up": np.nan}
    acc = float((p == y).mean())
    tpr = float(((p == 1) & (y == 1)).sum() / max(1, (y == 1).sum()))
    tnr = float(((p == 0) & (y == 0)).sum() / max(1, (y == 0).sum()))
    return {"n": int(ok.sum()), "correct_ratio": acc, "info_coef": 2 * acc - 1, "timing_ratio": tpr + tnr - 1,
            "tpr": tpr, "tnr": tnr, "share_pred_up": float(p.mean())}


def hln_dm(p_model, p_bench, y):
    """HLN-modified DM test on 0/1 loss, h = 1. Positive statistic = model more accurate."""
    ok = np.isfinite(p_model) & np.isfinite(p_bench) & np.isfinite(y)
    d = (p_bench[ok] != y[ok]).astype(float) - (p_model[ok] != y[ok]).astype(float)
    n = len(d)
    if n < 10 or d.var() == 0:
        return np.nan, np.nan
    dm = d.mean() / np.sqrt(d.var(ddof=0) / n)
    hln = dm * np.sqrt((n - 1) / n)
    return float(hln), float(2 * (1 - stats.t.cdf(abs(hln), df=n - 1)))


def strategy_stats(ret: pd.Series):
    ret = ret.dropna()
    if len(ret) < 20:
        return {}
    by_year = ret.groupby(ret.index.year)
    yearly_mdd = by_year.apply(lambda r: float((r.cumsum() - r.cumsum().cummax()).min()))
    yearly_mean = by_year.mean()
    t_year = yearly_mean.mean() / (yearly_mean.std(ddof=1) / np.sqrt(len(yearly_mean))) if len(yearly_mean) > 1 else np.nan
    return {"mean_daily": ret.mean(), "t_daily": ret.mean() / (ret.std() / np.sqrt(len(ret))),
            "t_annual_obs": t_year, "sharpe": ret.mean() / ret.std() * np.sqrt(252),
            "avg_yearly_mdd": yearly_mdd.mean(), "total_simple": ret.sum()}


# ---------------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true", default=config.FAST)
    ap.add_argument("--unbalanced", action="store_true")
    ap.add_argument("--models", default=",".join(MODELS))
    a = ap.parse_args(argv)
    names = [m for m in a.models.split(",") if m]
    T0 = time.time()

    Xdf, vix, spx = build_features(config.ML_START)
    y_all = (vix.shift(-1) > vix).astype(float)
    y_all[vix.shift(-1).isna()] = np.nan

    # keep only features with full history over the training window (drop late starters)
    t0_pos = int(np.searchsorted(Xdf.index, pd.Timestamp(config.TEST_START)))
    first_needed = Xdf.index[max(0, t0_pos - config.TRAIN_WINDOW - config.VALID_WINDOW)]
    first_valid = Xdf.apply(lambda c: c.first_valid_index())
    dropped = first_valid[(first_valid.isna()) | (first_valid > first_needed)].index.tolist()
    Xdf = Xdf.drop(columns=dropped)
    # ... and features with frequent gaps after that date (e.g. missing early high/low prices)
    gappy = Xdf.loc[first_needed:].isna().mean()
    gappy = gappy[gappy > 0.02].index.tolist()
    Xdf = Xdf.drop(columns=gappy)
    dropped += gappy
    if dropped:
        print(f"Dropped {len(dropped)} features (no history before {first_needed.date()} or >2% gaps): {dropped}")
    Xdf = Xdf.ffill()
    keep = Xdf.notna().all(axis=1)
    Xdf, vix_k, y_s = Xdf[keep], vix[keep], y_all[keep]
    dates = Xdf.index
    X = Xdf.to_numpy(float)
    y = y_s.to_numpy(float)
    t0 = int(np.searchsorted(dates, pd.Timestamp(config.TEST_START)))
    v0 = t0 - config.VALID_WINDOW
    s0 = max(0, v0 - config.TRAIN_WINDOW)
    print(f"Features: {X.shape[1]} | sample {dates[0].date()}..{dates[-1].date()} | "
          f"train {dates[s0].date()}..{dates[v0 - 1].date()} ({v0 - s0} obs) | "
          f"validation {dates[v0].date()}..{dates[t0 - 1].date()} | test from {dates[t0].date()}")

    trainer = Trainer(fast=a.fast, balanced=config.BALANCED and not a.unbalanced, folds=config.CV_FOLDS)
    preds, probas, val_rows, retr_log, n_retr, one_model, final_models = {}, {}, [], [], {}, {}, {}

    for nm in [m for m in MODELS if m in names]:
        tic = time.time()
        print(f"  fitting {nm} (initial grid search on {v0 - s0} obs) ...", flush=True)
        m0, info = trainer.fit(nm, X[s0:v0], y[s0:v0])
        if nm != "ENS":
            trainer.best_params[nm] = info["params"]
        val_acc = float((m0.predict(X[v0:t0]) == y[v0:t0]).mean())
        val_rows.append({"model": nm, "cv_acc": info["cv_acc"], "train_acc": info["train_acc"],
                         "validation_acc": val_acc, "params": str(info["params"])})
        # step 3 starts from a model refit on the most recent 3,600 obs (train + validation)
        lo = max(0, t0 - config.TRAIN_WINDOW)
        m_start, _ = trainer.fit(nm, X[lo:t0], y[lo:t0], seed=100)
        one_model[nm] = (m_start.predict_proba(X[t0:])[:, 1] > 0.5).astype(float)
        p, pr, k, mfinal = closed_loop(nm, trainer, X, y, t0, m_start, retr_log, dates)
        preds[nm], probas[nm], n_retr[nm], final_models[nm] = p, pr, k, mfinal
        print(f"  {nm:4s} validation acc {val_acc:.3f} | retrains {k:2d} | "
              f"test acc {np.nanmean((p[t0:] == y[t0:])[np.isfinite(y[t0:])]):.3f} | {time.time() - tic:.0f}s")

    har = har_direction(vix_k, t0).to_numpy()
    preds["HAR"] = har
    allnames = [m for m in MODELS if m in preds] + ["HAR"]

    # ---------------- predictions frame ----------------
    vix_next = vix_k.shift(-1)
    vix_ret = (vix_next / vix_k - 1)
    P = pd.DataFrame({"vix": vix_k, "vix_next": vix_next, "y": y}, index=dates)
    for nm in allnames:
        P[f"pred_{nm}"] = preds[nm]
    for nm in probas:
        P[f"prob_{nm}"] = probas[nm]
    test = P.iloc[t0:].copy()
    test.to_csv(OUT / "predictions.csv")

    # VIXY (tradable proxy, from 2011)
    try:
        vixy = yahoo("VIXY", start="2011-01-01")["VIXY"]
        vixy_ret = (vixy.shift(-1) / vixy - 1).reindex(test.index)
    except Exception:
        vixy_ret = pd.Series(np.nan, index=test.index)

    periods = {"paper_2010_2020": (config.TEST_START, config.PAPER_TEST_END),
               "extension_2021_now": ("2021-01-01", str(dates[-1].date())),
               "full_2010_now": (config.TEST_START, str(dates[-1].date()))}
    rows, strat_rows = [], []
    for per, (a_, b_) in periods.items():
        sl = test.loc[a_:b_]
        yy = sl["y"].to_numpy()
        for nm in allnames:
            pp = sl[f"pred_{nm}"].to_numpy()
            cs = classification_stats(pp, yy)
            hln, pv = hln_dm(pp, sl["pred_HAR"].to_numpy(), yy) if nm != "HAR" else (np.nan, np.nan)
            sig = pd.Series(np.where(pp == 1, 1.0, -1.0), index=sl.index).where(np.isfinite(pp))
            r_vix = sig * vix_ret.reindex(sl.index)
            ss = strategy_stats(r_vix)
            pos_chg = sig.diff().abs().fillna(0)
            r_vixy = sig * vixy_ret.reindex(sl.index) - pos_chg * config.TRADING_COST_BP / 1e4 / 2
            sv = strategy_stats(r_vixy)
            big = (vix_ret.reindex(sl.index).abs() > 0.20)
            up_sp = big & (vix_ret.reindex(sl.index) > 0)
            dn_sp = big & (vix_ret.reindex(sl.index) < 0)
            rows.append({"period": per, "model": nm, **cs, "hln_vs_har": hln, "hln_pvalue": pv,
                         "retrains": n_retr.get(nm, np.nan),
                         "one_model_acc": classification_stats(one_model[nm][test.index.get_indexer(sl.index)], yy)["correct_ratio"]
                         if nm in one_model else np.nan,
                         "up_spikes": int(up_sp.sum()), "acc_up_spikes": float((pp[up_sp.to_numpy()] == 1).mean()) if up_sp.any() else np.nan,
                         "down_spikes": int(dn_sp.sum()), "acc_down_spikes": float((pp[dn_sp.to_numpy()] == 0).mean()) if dn_sp.any() else np.nan})
            strat_rows.append({"period": per, "model": nm, **{f"vix_{k}": v for k, v in ss.items()},
                               **{f"vixy_{k}": v for k, v in sv.items()}})
    M = pd.DataFrame(rows)
    S = pd.DataFrame(strat_rows)
    M.to_csv(OUT / "metrics.csv", index=False)
    S.to_csv(OUT / "strategy.csv", index=False)
    pd.DataFrame(val_rows).to_csv(OUT / "validation.csv", index=False)
    RL = pd.DataFrame(retr_log)
    if len(RL):
        RL["retrain_date"] = dates[RL["retrain_index"].to_numpy()]
        RL["train_from_date"] = dates[RL["train_from"].to_numpy()]
    RL.to_csv(OUT / "retrains.csv", index=False)

    # yearly accuracy
    yr = []
    for nm in allnames:
        ok = test["y"].notna() & test[f"pred_{nm}"].notna()
        acc = (test.loc[ok, f"pred_{nm}"] == test.loc[ok, "y"]).groupby(test.loc[ok].index.year).mean()
        yr.append(acc.rename(nm))
    Y = pd.concat(yr, axis=1)
    Y.to_csv(OUT / "metrics_by_year.csv")

    # feature importance (AdaBoost, as in the paper; RF as a cross-check)
    cols = Xdf.columns
    imp = {}
    for nm in ("AB", "RF", "DT"):          # average over every model fitted (paper: all AB models)
        if trainer.importances.get(nm):
            imp[nm] = pd.Series(np.mean(trainer.importances[nm], axis=0), index=cols)
    I = pd.DataFrame(imp)
    if not I.empty:
        I["group"] = [feature_group(c) for c in I.index]
        I.sort_values(I.columns[0], ascending=False).to_csv(OUT / "feature_importance.csv")

    # next-day live signal (the last row has no target yet)
    last = dates[-1]
    live = {nm: (int(final_models[nm].predict(X[-1:])[0]), float(final_models[nm].predict_proba(X[-1:])[0, 1]))
            for nm in final_models}
    pd.DataFrame([{"as_of_close": last.date(), "model": k, "predict_up": v[0], "prob_up": v[1]} for k, v in live.items()]) \
        .to_csv(OUT / "next_day_signal.csv", index=False)

    # ---------------- figures ----------------
    plt = plot_style()
    fig, ax = plt.subplots(figsize=(10, 3.8))
    paper = {"NB": .487, "LR": .552, "DT": .582, "RF": .560, "AB": .569, "MLP": .530, "ENS": .566, "HAR": .525}
    mm = M[M.period == "paper_2010_2020"].set_index("model")["correct_ratio"]
    me = M[M.period == "extension_2021_now"].set_index("model")["correct_ratio"]
    xs = np.arange(len(allnames))
    ax.bar(xs - 0.27, [paper.get(n, np.nan) for n in allnames], 0.27, color=C["grey"], label="Bai & Cai (2010-2020)")
    ax.bar(xs, [mm.get(n, np.nan) for n in allnames], 0.27, color=C["blue"], label="Replication (2010-2020)")
    ax.bar(xs + 0.27, [me.get(n, np.nan) for n in allnames], 0.27, color=C["orange"], label="Extension (2021-now)")
    ax.axhline(0.5, color=C["dark"], lw=0.8, ls="--")
    ax.set_xticks(xs, allnames); ax.set_ylim(0.4, 0.65); ax.set_ylabel("Correct ratio")
    ax.set_title("Next-day VIX direction: accuracy by model"); ax.legend(fontsize=8, ncol=3)
    fig.savefig(OUT / "fig_e1_accuracy.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 3.8))
    for nm, col in zip(allnames, [C["grey"], C["teal"], C["green"], C["purple"], C["red"], C["orange"], C["blue"], C["dark"]]):
        sig = pd.Series(np.where(test[f"pred_{nm}"] == 1, 1.0, -1.0), index=test.index)
        ax.plot(test.index, (sig * vix_ret.reindex(test.index)).fillna(0).cumsum(), lw=1.2 if nm in ("AB", "ENS", "HAR") else 0.7,
                color=col, label=nm)
    ax.axvline(pd.Timestamp("2021-01-01"), color=C["grey"], ls=":", lw=1)
    ax.set_ylabel("Cumulative sum of daily returns"); ax.legend(fontsize=8, ncol=8)
    ax.set_title("Simulated long/short VIX strategy (paper's test: VIX itself is not tradable)")
    fig.savefig(OUT / "fig_e2_strategy.png"); plt.close(fig)

    if not I.empty:
        top = I[I.columns[0]].sort_values(ascending=False).head(15)[::-1]
        grp = I.groupby("group")[I.columns[0]].sum().sort_values()
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
        ax[0].barh(top.index.str.replace("__", ": "), top.values, color=C["blue"])
        ax[0].set_title(f"Top 15 features ({I.columns[0]} importance, avg over all fits)")
        ax[1].barh(grp.index, grp.values, color=C["teal"])
        ax[1].set_title("Importance by variable group")
        fig.tight_layout(); fig.savefig(OUT / "fig_e3_importance.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 3.6))
    for nm, col in (("AB", C["red"]), ("DT", C["green"]), ("ENS", C["blue"]), ("HAR", C["dark"])):
        if nm in Y:
            ax.plot(Y.index, Y[nm], "-o", ms=3, color=col, label=nm)
    ax.axhline(0.5, color=C["grey"], ls="--", lw=0.8); ax.axvline(2020.5, color=C["grey"], ls=":", lw=1)
    ax.set_ylabel("Correct ratio"); ax.set_title("Accuracy by year (left of dotted line = paper's sample)")
    ax.legend(fontsize=8, ncol=4)
    fig.savefig(OUT / "fig_e4_yearly.png"); plt.close(fig)

    # ---------------- summary ----------------
    show = M[["period", "model", "n", "correct_ratio", "info_coef", "timing_ratio", "hln_vs_har", "hln_pvalue",
              "retrains", "one_model_acc"]]
    show_s = S[["period", "model", "vix_mean_daily", "vix_sharpe", "vix_avg_yearly_mdd", "vixy_mean_daily", "vixy_sharpe"]]
    md = ["# Part E - Bai & Cai (2025) replication", "",
          f"Features used: {X.shape[1]} | test {dates[t0].date()} .. {dates[-1].date()} | fast={a.fast} | "
          f"balanced={trainer.balanced} | runtime {(time.time() - T0) / 60:.1f} min",
          f"FRED series missing: {fred_missing() or 'none'}", "",
          "## Validation (last 400 obs of 2009)", md_table(pd.DataFrame(val_rows)[["model", "cv_acc", "train_acc", "validation_acc"]], "{:.3f}"), "",
          "## Classification", md_table(show, "{:.3f}"), "", "## Strategy", md_table(show_s, "{:.4f}"), "",
          "## Next-day signal", str(live)]
    (OUT / "summary.md").write_text("\n".join(md))
    print("\n".join(md))
    save_results("part_e_ml", {
        "n_features": X.shape[1], "dropped_features": dropped, "fast": a.fast,
        "fred_series_missing": fred_missing(),
        "test_start": dates[t0].date(), "test_end": dates[-1].date(),
        "validation": val_rows, "metrics": M.to_dict("records"), "strategy": S.to_dict("records"),
        "top_features": I[I.columns[0]].sort_values(ascending=False).head(15).to_dict() if not I.empty else {},
        "group_importance": I.groupby("group")[I.columns[0]].sum().sort_values(ascending=False).to_dict() if not I.empty else {},
        "next_day_signal": {"as_of": last.date(), **{k: v[1] for k, v in live.items()}},
        "runtime_min": (time.time() - T0) / 60})


if __name__ == "__main__":
    main()
