#!/usr/bin/env python
"""Motion quality of every preprocessed scan, from the SPM12 realignment parameters (rp_*.txt).

    python motion_qc.py                      # all scans found under preproc_root
    python motion_qc.py --out-dir /path/qc

Per scan: mean / median / max framewise displacement (FD, Power et al.: translations in mm
+ 50 mm x rotations in rad), share of volumes above 0.2 / 0.5 mm, and the range of
translation (mm) and rotation (deg) over the scan. Writes ``motion_qc_scans.csv``,
``motion_qc_subjects.csv`` and ``motion_qc.png`` in ``--out-dir`` (default
``<output_root>/qc``). Reads only the small text files.
"""
from __future__ import annotations

import re
from argparse import ArgumentParser
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import decoder as dec
import scans as sc

NAME = re.compile(r"^rp_(sub-(?P<sub>[^_]+)_ses-(?P<ses>[^_]+)_task-(?P<task>[^_]+)(?:_run-(?P<run>[^_]+))?)_bold\.txt$")
FD_HIGH, FD_MID = 0.5, 0.2
# Flags: a scan is "bad" when its mean FD or its share of high-motion volumes is large.
BAD_MEAN_FD, BAD_PCT_HIGH = 0.3, 20.0


def scan_stats(path):
    motion = sc.load_motion(path)
    fd = sc.framewise_displacement(motion)
    fd[0] = 0.0
    trans = motion[:, :3].max(axis=0) - motion[:, :3].min(axis=0)
    rot = np.degrees(motion[:, 3:].max(axis=0) - motion[:, 3:].min(axis=0))
    return {
        "n_volumes": len(fd),
        "mean_fd": fd.mean(), "median_fd": np.median(fd), "max_fd": fd.max(),
        "pct_fd_gt_0.2": 100 * (fd > FD_MID).mean(), "pct_fd_gt_0.5": 100 * (fd > FD_HIGH).mean(),
        "trans_range_mm": trans.max(), "rot_range_deg": rot.max(),
    }, fd


def main():
    parser = ArgumentParser(description=__doc__, formatter_class=__import__("argparse").RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=str(dec.HERE / "config.json"))
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args()
    config = dec.load_config(dec.resolve_path(args.config))
    preproc = dec.resolve_path(config["preproc_root"])
    out_dir = Path(args.out_dir) if args.out_dir else dec.resolve_path(config["output_root"]) / "qc"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows, traces = [], {}
    for path in sorted(preproc.glob("sub-*/ses-*/func/rp_*_bold.txt")):
        match = NAME.match(path.name)
        if not match:
            continue
        try:
            stats, fd = scan_stats(path)
        except Exception as exc:  # noqa: BLE001 - reported in the table
            rows.append({"subject": f"sub-{match['sub']}", "scan": match.group(1), "problem": str(exc)})
            continue
        rows.append({"subject": f"sub-{match['sub']}", "session": f"ses-{match['ses']}", "task": match["task"],
                     "run": match["run"] or "", "scan": match.group(1), **stats})
        traces[match.group(1)] = fd
    scans = pd.DataFrame(rows)
    scans["flag"] = (scans["mean_fd"] > BAD_MEAN_FD) | (scans["pct_fd_gt_0.5"] > BAD_PCT_HIGH)
    scans.to_csv(out_dir / "motion_qc_scans.csv", index=False)

    subjects = scans.groupby("subject").agg(
        n_scans=("scan", "size"), mean_fd=("mean_fd", "mean"), worst_scan_mean_fd=("mean_fd", "max"),
        pct_fd_gt_0_5_mean=("pct_fd_gt_0.5", "mean"), max_fd=("max_fd", "max"), n_flagged=("flag", "sum"),
    ).sort_values("mean_fd", ascending=False)
    subjects.to_csv(out_dir / "motion_qc_subjects.csv")

    order = subjects.sort_values("mean_fd").index.tolist()
    fig, axes = plt.subplots(1, 2, figsize=(16, 8), gridspec_kw={"width_ratios": [1.2, 1]})
    colors = {"video": "#1f77b4", "rest": "#7f7f7f", "memoryT": "#2ca02c", "memoryP": "#ff7f0e", "localiser": "#d62728"}
    for _, row in scans.dropna(subset=["mean_fd"]).iterrows():
        y = order.index(row["subject"])
        axes[0].scatter(row["mean_fd"], y, color=colors.get(row["task"], "k"), s=28, alpha=0.85,
                        edgecolor="black" if row["flag"] else "none", linewidth=1.2)
    axes[0].axvline(BAD_MEAN_FD, color="grey", linestyle="--", linewidth=0.8)
    axes[0].set_yticks(range(len(order)))
    axes[0].set_yticklabels(order, fontsize=8)
    axes[0].set_xlabel("Mean FD per scan [mm]  (black edge = flagged)")
    axes[0].legend(handles=[plt.Line2D([], [], marker="o", ls="", color=c, label=t) for t, c in colors.items()], fontsize=8)
    axes[0].grid(axis="x", alpha=0.2)
    data = [scans.loc[scans["subject"] == s, "pct_fd_gt_0.5"].dropna().to_numpy() for s in order]
    axes[1].barh(range(len(order)), [d.max() if len(d) else 0 for d in data], color="#d62728", alpha=0.7)
    axes[1].set_yticks(range(len(order)))
    axes[1].set_yticklabels([])
    axes[1].set_xlabel("Worst scan: % of volumes with FD > 0.5 mm")
    axes[1].grid(axis="x", alpha=0.2)
    fig.suptitle("Motion quality per subject (SPM12 realignment parameters)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "motion_qc.png", dpi=150)

    pd.set_option("display.width", 220, "display.max_columns", 30)
    print(f"{len(scans)} scans, {scans['subject'].nunique()} subjects  ->  {out_dir}")
    print("\n=== subjects, worst first ===")
    print(subjects.round(3).to_string())
    print(f"\n=== flagged scans (mean FD > {BAD_MEAN_FD} or > {BAD_PCT_HIGH:g}% of volumes above {FD_HIGH} mm) ===")
    flagged = scans[scans["flag"]]
    print(flagged[["subject", "scan", "n_volumes", "mean_fd", "max_fd", "pct_fd_gt_0.5", "trans_range_mm", "rot_range_deg"]]
          .round(2).to_string(index=False) if len(flagged) else "none")
    print("\n=== by task ===")
    print(scans.groupby("task")[["mean_fd", "pct_fd_gt_0.5", "max_fd"]].agg(["median", "max"]).round(3).to_string())


if __name__ == "__main__":
    main()
