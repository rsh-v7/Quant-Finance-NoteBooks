"""
Run every part, then collect the headline numbers into outputs/results_summary.md and zip
the outputs folder (outputs.zip) so a run can be archived or shared in one file.

    python run_all.py                 # A, C, D, E  (E with full grids)
    python run_all.py --fast          # E with small grids (much quicker)
    python run_all.py --only A,D      # a subset
    python run_all.py --live          # also take live NSE snapshots (market hours only)
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"

PARTS = {
    "A": ("part_a_whitepaper.py", "White-paper worked example (offline)"),
    "D": ("part_d_vrp.py", "Variance risk premium, US and India (Yahoo)"),
    "C": ("part_c_bhavcopy_history.py", "Daily India VIX from NSE bhavcopies vs official"),
    "E": ("part_e_ml_bai_cai.py", "Bai & Cai adaptive ML replication (Yahoo + FRED)"),
    "B": ("part_b_live_snapshot.py", "Live NSE order book snapshot(s)"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--only", default="A,D,C,E")
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--live-loop", type=int, default=15)
    a = ap.parse_args()
    todo = [p.strip().upper() for p in a.only.split(",") if p.strip()]
    if a.live and "B" not in todo:
        todo.append("B")
    OUT.mkdir(exist_ok=True)
    log = []
    for p in todo:
        script, desc = PARTS[p]
        args = [sys.executable, str(ROOT / script)]
        if p == "E" and a.fast:
            args.append("--fast")
        if p == "B":
            args += ["--loop", str(a.live_loop), "--every", "60"]
        print(f"\n{'=' * 80}\nPart {p}: {desc}\n{'=' * 80}", flush=True)
        t = time.time()
        rc = subprocess.call(args, cwd=ROOT)
        log.append((p, desc, rc, time.time() - t))

    parts = ["# Results summary", "", "| Part | Description | Status | Minutes |", "|---|---|---|---|"]
    parts += [f"| {p} | {d} | {'ok' if rc == 0 else f'FAILED ({rc})'} | {s / 60:.1f} |" for p, d, rc, s in log]
    for sub in ("part_a", "part_b", "part_c", "part_d", "part_e"):
        f = OUT / sub / "summary.md"
        if f.exists():
            parts += ["", "---", "", f.read_text()]
    (OUT / "results_summary.md").write_text("\n".join(parts))
    zipf = shutil.make_archive(str(ROOT / "outputs"), "zip", OUT)
    print(f"\nDone. Outputs are in outputs/ and zipped to {zipf}.")
    for p, d, rc, s in log:
        print(f"  Part {p}: {'ok' if rc == 0 else 'FAILED'} ({s / 60:.1f} min)")


if __name__ == "__main__":
    main()
