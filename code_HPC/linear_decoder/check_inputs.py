#!/usr/bin/env python
"""Pre-execution checks: inputs of every subject, voxel grids, label balance, disk and storage.

Reads only NIfTI headers, events and motion files (no BOLD data), so it is cheap to run
before submitting anything.

    python check_inputs.py                              # all subjects of runs_video, both ROIs
    python check_inputs.py --roi cortical --subjects 06 07
    python check_inputs.py --csv /path/inputs.csv

For every subject it checks

  * video scans (training): preprocessed BOLD, realignment parameters (one row per
    volume), events (covered by the scan), per-scan ROI mask
  * every scan to decode (rest pre/post/post_second, memoryT, memoryP, localiser): the
    same files, plus whether it sits on the voxel grid of the training scans (otherwise it
    is skipped by the decoding stage) and whether it has its own mask
  * the labels: TRs per category and number of hotels, i.e. whether every leave-one-hotel-out
    training set contains both classes of every classifier
  * name collisions between the scans of a subject
  * expected storage (decoder inputs, classifiers, maps, decoding tables, figures) against
    the free disk space

Nothing is written except the optional ``--csv``.
"""
from __future__ import annotations

import shutil
from argparse import ArgumentParser
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

import decoder as dec
import decoding
import scans as sc

ASSUMED_VOXELS = {"cortical": 180_000, "hippocampal": 3_500}  # 1.4 mm voxels, used while masks are missing
BYTES_FIGURE = 0.3e6
BYTES_CSV_PER_TR = 2 * 260  # probabilities + decision function


def header(path):
    """(shape, affine) from the NIfTI header only; None when the file is missing / unreadable."""
    try:
        img = nib.load(str(path))
        return tuple(img.shape), np.asarray(img.affine)
    except Exception:  # noqa: BLE001 - reported as a problem, not raised
        return None


def grids_match(a, b):
    return a is not None and b is not None and a[0][:3] == b[0][:3] and np.allclose(a[1], b[1], atol=1e-3)


def inspect_scan(scan, need_events, need_mask, reference_grid, tr):
    row = {"scan": scan.name, "role": scan.role, **sc.scan_flags(scan)}
    problems = []
    bold = header(scan.bold_path) if row["bold_found"] else None
    row["n_volumes"] = bold[0][3] if bold and len(bold[0]) == 4 else np.nan
    row["grid"] = "x".join(map(str, bold[0][:3])) if bold else ""
    if not row["bold_found"]:
        problems.append("BOLD missing")
    elif bold is None or len(bold[0]) != 4:
        problems.append("BOLD unreadable / not 4D")
    if not row["motion_found"]:
        problems.append("motion file missing")
    elif bold is not None and len(bold[0]) == 4:
        try:
            n_rows = len(sc.load_motion(scan.motion_path))
            if n_rows != row["n_volumes"]:
                problems.append(f"motion has {n_rows} rows, BOLD {row['n_volumes']} volumes")
        except sc.ScanSkip as exc:
            problems.append(str(exc))
    if need_events and not row["events_found"]:
        problems.append("events missing")
    if row["events_found"] and bold is not None and len(bold[0]) == 4:
        events = pd.read_csv(scan.events_path, sep="\t")
        last = float((events["onset"].astype(float) + events["duration"].astype(float)).max())
        row["events_end_s"] = round(last, 1)
        if last > row["n_volumes"] * tr:
            problems.append(f"events end at {last:.0f} s, after the scan ({row['n_volumes'] * tr:.0f} s)")
    if need_mask and scan.mask_error:
        problems.append(scan.mask_error)
    elif need_mask and not row["mask_found"]:
        problems.append("mask missing")
    elif need_mask and bold is not None and len(bold[0]) == 4:
        mask_problems, n_voxels = sc.mask_on_bold(scan, bold[0][:3], bold[1])
        problems.extend(mask_problems)
        if not mask_problems:
            row["n_voxels_mask"] = n_voxels
            row["acquisition"] = scan.acquisition
    if bold is not None and reference_grid is not None:
        row["same_grid_as_training"] = grids_match((bold[0][:3], bold[1]), reference_grid)
    row["problems"] = "; ".join(problems)
    return row, ((bold[0][:3], bold[1]) if bold else None)


def label_table(config, spec, scan, n_volumes):
    events = pd.read_csv(scan.events_path, sep="\t")
    labels, mask, hotels, _ = dec.create_shifted_labels_and_hotel_groups(
        events=events, n_volumes=int(n_volumes), tr=float(config["tr"]), delay=float(spec["hrf_delay"]),
        category_col="trial_type", hotel_col="hotel_id", label_mode=spec["internal_label_mode"],
        categories=spec["categories"], qst_2_category=config["qst_2_category"],
    )
    labels, hotels = np.asarray(labels), np.asarray(hotels)
    return pd.DataFrame({"label": labels[mask], "hotel_id": hotels[mask], "scan": scan.name})


def check_subject(config, spec, subject, assumed_voxels):
    rows, notes = [], []
    tr = float(config["tr"])
    video = sc.video_scans(config, subject)
    reference, training_labels = None, []
    for scan in video:
        row, grid = inspect_scan(scan, True, True, reference, tr)
        reference = reference or grid
        row.update(task="video (training)", n_hotels=np.nan)
        rows.append(row)
        if scan.events_path.exists() and row["n_volumes"] == row["n_volumes"]:
            training_labels.append(label_table(config, spec, scan, row["n_volumes"]))
    labels = pd.concat(training_labels, ignore_index=True) if training_labels else pd.DataFrame(columns=["label", "hotel_id"])
    counts = labels["label"].value_counts().to_dict()
    hotels = labels.groupby("label")["hotel_id"].nunique().to_dict()
    n_hotels = int(labels["hotel_id"].nunique()) if len(labels) else 0
    candidates = decoding.targets_for(spec["categories"])
    try:
        usable, dropped = decoding.usable_targets(candidates, labels["label"].to_numpy(), labels["hotel_id"].to_numpy())
        for target, reason in dropped.items():
            notes.append(f"no {target!r} classifier will be trained: {reason}")
    except ValueError as exc:
        notes.append(f"CANNOT TRAIN: {exc}")
    if n_hotels < 3:
        notes.append(f"only {n_hotels} hotel(s) for leave-one-hotel-out CV")

    targets_to_decode = [("rest", scan) for scan in sc.rest_scans(config, subject)]
    for task in ("memoryT", "memoryP", "localiser"):
        found = sc.discover_scans(config, subject, task)
        targets_to_decode += [(task, scan) for scan in found] or [(task, None)]
    for task, scan in targets_to_decode:
        if scan is None:
            rows.append({"task": task, "scan": f"sub-{subject}_task-{task}", "problems": "no preprocessed scan found"})
            continue
        need_events = task != "rest"
        row, _ = inspect_scan(scan, need_events, True, reference, tr)
        row["task"] = task
        rows.append(row)
    for scan in video:  # the question periods are decoded from the video runs with their own masks
        rows.append({**{k: v for k, v in rows[video.index(scan)].items() if k != "task"}, "task": "memory_encoding_question"})

    table = pd.DataFrame(rows)
    table.insert(0, "subject", f"sub-{subject}")
    for column in ("n_voxels_mask", "n_volumes", "same_grid_as_training"):
        if column not in table.columns:
            table[column] = np.nan
    names = [r["scan"] for r in rows if r["task"] != "memory_encoding_question"]
    for duplicate in sorted({n for n in names if names.count(n) > 1}):
        notes.append(f"scan name {duplicate} used more than once")
    return table, labels, counts, hotels, n_hotels, notes


def storage_estimate(n_voxels, n_train_tr, table, targets):
    """Bytes per (subject, ROI, experiment) of every output kind."""
    n_decode_tr = float(table.loc[table["task"].isin(["rest", "memoryT", "memoryP", "localiser"]), "n_volumes"].fillna(0).sum())
    n_decode_tr += float(len(table[table["task"] == "memory_encoding_question"]) * 60)
    return {
        "pck (X float32, gzip)": n_train_tr * n_voxels * 4 * 0.92,
        "classifiers (compact)": len(targets) * n_voxels * 3 * 8,
        "maps": len(targets) * (0.3e6 + n_voxels * 0.6) + 0.3e6,
        "decoding csv": n_decode_tr * BYTES_CSV_PER_TR + n_train_tr * BYTES_CSV_PER_TR,
        "evaluation csv": 0.5e6,
        "figures": BYTES_FIGURE * 14,
    }


def human(n):
    for unit in ("B", "kB", "MB", "GB", "TB"):
        if abs(n) < 1000 or unit == "TB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{int(n)} B"
        n /= 1000


def main():
    parser = ArgumentParser(description=__doc__, formatter_class=lambda prog: __import__("argparse").RawDescriptionHelpFormatter(prog))
    parser.add_argument("--config", default=str(dec.HERE / "config.json"))
    parser.add_argument("--roi", choices=["cortical", "hippocampal", "both"], default="both")
    parser.add_argument("--experiment", default="6class_delay4_C1")
    parser.add_argument("--subjects", nargs="+", default=None, help="default: every subject of runs_video")
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--n-experiments", type=int, default=1, help="how many experiments (C values) per ROI will be stored")
    parser.add_argument("--csv", default=None, help="write the scan-by-scan table here")
    args = parser.parse_args()

    base = dec.load_config(dec.resolve_path(args.config))
    if args.output_root:
        base["output_root"] = args.output_root
    spec = dec.lookup_experiment(args.experiment)
    subjects = [dec.normalize_subject(s) for s in (args.subjects or base["runs_video"].keys())]
    rois = ["cortical", "hippocampal"] if args.roi == "both" else [args.roi]
    all_tables, summary_rows, notes_by_subject = [], [], {}
    total_bytes = {roi: 0.0 for roi in rois}
    for roi in rois:
        config = dec.apply_roi_config(base, roi)
        config["fd_censoring"] = False
        targets = decoding.targets_for(spec["categories"])
        for subject in subjects:
            if subject not in config["runs_video"]:
                notes_by_subject.setdefault(subject, []).append("not in runs_video")
                continue
            table, labels, counts, hotels, n_hotels, notes = check_subject(config, spec, subject, ASSUMED_VOXELS[roi])
            table.insert(1, "roi", roi)
            all_tables.append(table)
            training = table[table["task"] == "video (training)"]
            masks = training["n_voxels_mask"].dropna()
            n_voxels = int(masks.min()) if len(masks) == len(training) and len(masks) else ASSUMED_VOXELS[roi]
            voxel_source = "mask" if len(masks) == len(training) and len(masks) else "assumed"
            estimate = storage_estimate(n_voxels, len(labels), table, targets)
            total_bytes[roi] += sum(estimate.values()) * args.n_experiments
            n_problem = int((table["problems"].fillna("") != "").sum())
            summary_rows.append({
                "subject": f"sub-{subject}", "roi": roi, "n_scans": len(table), "n_scans_with_problem": n_problem,
                "n_training_TRs": len(labels), "n_hotels": n_hotels,
                **{f"n_{label}": counts.get(label, 0) for label in spec["categories"]},
                "n_voxels": n_voxels, "voxels_from": voxel_source,
                "est_storage_per_experiment": sum(estimate.values()),
            })
            notes_by_subject.setdefault(subject, []).extend(notes)

    full = pd.concat(all_tables, ignore_index=True) if all_tables else pd.DataFrame()
    summary = pd.DataFrame(summary_rows)
    pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_colwidth", 90)
    print("\n=== per subject and ROI ===")
    if len(summary):
        shown = summary.copy()
        shown["est_storage_per_experiment"] = shown["est_storage_per_experiment"].map(human)
        print(shown.to_string(index=False))

    print("\n=== problems found (scan by scan; missing masks are counted separately) ===")
    if len(full):
        rest_of = full["problems"].fillna("").str.replace("mask missing", "", regex=False).str.strip("; ").str.replace(r";\s*;", ";", regex=True)
        flagged = full.assign(problems=rest_of)[rest_of != ""].drop_duplicates(["subject", "scan", "problems"])
        print(flagged[["subject", "task", "scan", "problems"]].to_string(index=False) if len(flagged) else "none")
        unique = full.drop_duplicates(["subject", "scan", "roi"])
        print(f"\nbilateral ROI masks missing: {int((~unique['mask_found'].fillna(False).astype(bool)).sum())} of {len(unique)} (subject x scan x ROI)")
        other_grid = full[(full["same_grid_as_training"] == False) & (full["task"] != "video (training)")].drop_duplicates("scan")  # noqa: E712
        every = full[full["task"] != "video (training)"].drop_duplicates("scan")
        print("\n=== scans on another voxel grid than the training scans (skipped by the decoding stage) ===")
        if len(other_grid):
            print(other_grid.groupby("task").size().rename("n_scans_other_grid").to_frame().join(
                every.groupby("task").size().rename("n_scans")).to_string())
        else:
            print("none")
    print("\n=== label notes ===")
    any_note = False
    for subject, notes in notes_by_subject.items():
        for note in dict.fromkeys(notes):
            print(f"sub-{subject}: {note}")
            any_note = True
    if not any_note:
        print("none")

    output_root = dec.resolve_path(base["output_root"])
    probe = output_root
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    disk = shutil.disk_usage(probe)
    needed = sum(total_bytes.values())
    print("\n=== disk ===")
    print(f"output root         : {output_root}")
    print(f"free space          : {human(disk.free)} of {human(disk.total)} ({disk.used / disk.total:.0%} used)")
    for roi in rois:
        print(f"expected, {roi:<12}: {human(total_bytes[roi])} for {len(subjects)} subjects x {args.n_experiments} experiment(s)")
    print(f"expected, total     : {human(needed)}  ->  {'OK' if needed < 0.5 * disk.free else 'TOO TIGHT'} (limit: half of the free space)")
    if output_root.exists():
        existing = sorted(p.name for p in output_root.rglob("run_config.json"))
        print(f"existing results    : {len(existing)} run_config.json already under the output root (kept unless --overwrite)")
    if args.csv and len(full):
        Path(args.csv).parent.mkdir(parents=True, exist_ok=True)
        full.to_csv(args.csv, index=False)
        print(f"\nscan table written to {args.csv}")


if __name__ == "__main__":
    main()
