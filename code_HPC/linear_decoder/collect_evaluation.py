#!/usr/bin/env python
"""Stack the evaluation tables of every subject / ROI / experiment into group tables.

    python collect_evaluation.py                          # everything under output_root
    python collect_evaluation.py --experiment 6class_delay4_C1 --roi cortical

Reads ``<root>/<roi>/<experiment>/sub-XX/evaluation/*_metrics_{overall,per_fold,multiclass}.csv``
and ``*_confusion_multiclass.csv`` (each already starts with subject / roi / experiment
columns) and writes, in ``<root>/group_summary/``:

    metrics_overall.csv         one row per subject x roi x experiment x category
    metrics_per_fold.csv
    metrics_multiclass.csv
    confusion_multiclass.csv
    group_mean_by_category.csv  mean / sd / n over subjects of the per-subject fold means,
                                per roi x experiment x category (the table to compare ROIs)
    decoding_status.csv         every scan of every subject: decoded or why it was skipped
"""
from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path

import pandas as pd

import decoder as dec

KINDS = ("metrics_overall", "metrics_per_fold", "metrics_multiclass", "confusion_multiclass")
KEY_METRICS = ("accuracy", "balanced_accuracy", "precision", "recall", "f1", "roc_auc", "average_precision")


def collect(root, roi=None, experiment=None):
    root = Path(root)
    tables = {kind: [] for kind in KINDS}
    status = []
    for subject_dir in sorted(root.glob("*/*/sub-*")):
        roi_name, experiment_name = subject_dir.parents[1].name, subject_dir.parent.name
        if roi and roi_name != roi:
            continue
        if experiment and experiment_name not in (experiment, f"{experiment}_noFD"):
            continue
        for kind in KINDS:
            for path in sorted((subject_dir / "evaluation").glob(f"*_{kind}.csv")):
                tables[kind].append(pd.read_csv(path).assign(experiment_dir=experiment_name))
        path = subject_dir / "decoding" / "decoding_status.csv"
        if path.exists():
            status.append(pd.read_csv(path).assign(subject=subject_dir.name, roi=roi_name, experiment_dir=experiment_name))
    return {kind: pd.concat(parts, ignore_index=True) for kind, parts in tables.items() if parts}, (
        pd.concat(status, ignore_index=True) if status else pd.DataFrame())


def group_mean(overall):
    rows = []
    for (roi, experiment, category), part in overall.groupby(["roi", "experiment_dir", "category"], sort=False):
        row = {"roi": roi, "experiment": experiment, "category": category, "n_subjects": int(part["subject"].nunique())}
        for metric in KEY_METRICS:
            column = f"{metric}_mean"
            if column in part:
                row[f"{metric}_group_mean"] = part[column].mean()
                row[f"{metric}_group_sd"] = part[column].std()
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    parser = ArgumentParser(description=__doc__, formatter_class=__import__("argparse").RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=str(dec.HERE / "config.json"))
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--roi", default=None)
    parser.add_argument("--experiment", default=None)
    args = parser.parse_args()
    config = dec.load_config(dec.resolve_path(args.config))
    root = dec.resolve_path(args.output_root or config["output_root"])
    tables, status = collect(root, args.roi, args.experiment)
    if not tables:
        raise SystemExit(f"No evaluation tables found under {root}")
    out = root / "group_summary"
    out.mkdir(parents=True, exist_ok=True)
    for kind, table in tables.items():
        table.to_csv(out / f"{kind}.csv", index=False)
    if "metrics_overall" in tables:
        summary = group_mean(tables["metrics_overall"])
        summary.to_csv(out / "group_mean_by_category.csv", index=False)
        shown = ["roi", "experiment", "category", "n_subjects", "balanced_accuracy_group_mean", "balanced_accuracy_group_sd", "roc_auc_group_mean"]
        print(summary[[c for c in shown if c in summary]].round(3).to_string(index=False))
    if len(status):
        status.to_csv(out / "decoding_status.csv", index=False)
        print("\n" + status.groupby(["roi", "task", "status"]).size().rename("n_scans").to_string())
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
