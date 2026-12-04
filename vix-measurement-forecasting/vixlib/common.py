"""Shared helpers: output folders, results.json merging, plot style, polite HTTP session."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
CACHE = ROOT / "data_cache"


def outdir(part: str) -> Path:
    p = OUT / part
    p.mkdir(parents=True, exist_ok=True)
    return p


def cachedir(sub: str = "") -> Path:
    p = CACHE / sub if sub else CACHE
    p.mkdir(parents=True, exist_ok=True)
    return p


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else round(float(o), 6)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (pd.Timestamp,)):
        return o.strftime("%Y-%m-%d")
    if hasattr(o, "isoformat"):
        return o.isoformat()
    return o


def save_results(part: str, payload: dict) -> None:
    """Merge one part's headline numbers into outputs/results.json."""
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / "results.json"
    data = json.loads(f.read_text()) if f.exists() else {}
    data[part] = _clean(payload)
    data["_last_updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
    f.write_text(json.dumps(data, indent=2))


def plot_style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.dpi": 130, "savefig.dpi": 200, "savefig.bbox": "tight",
        "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": 0.25, "legend.frameon": False,
    })
    return plt


# colour palette used across all figures
C = {"blue": "#2563eb", "red": "#dc2626", "green": "#16a34a", "grey": "#6b7280",
     "orange": "#ea580c", "purple": "#7c3aed", "teal": "#0d9488", "dark": "#111827"}


def nse_session():
    """requests.Session with browser headers; NSE blocks default python user agents."""
    import requests
    s = requests.Session()
    s.headers.update({
        "User-Agent": ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
                       "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"),
        "Accept": "*/*",
        "Accept-Language": "en-US,en;q=0.9",
        "Referer": "https://www.nseindia.com/",
    })
    return s


def md_table(df: pd.DataFrame, floatfmt: str = "{:.4f}") -> str:
    """Tiny markdown table writer (avoids the optional `tabulate` dependency)."""
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, row in df.iterrows():
        cells = []
        for v in row.tolist():
            if isinstance(v, (float, np.floating)):
                cells.append("" if not np.isfinite(v) else floatfmt.format(v))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)
