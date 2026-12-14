#!/usr/bin/env python
"""
Apply a trained decoder to the other scans of the same subject (on the space from run01 video).

Scans (config ``decode_tasks``):

    rest        pre, post, post_second          every TR
    memoryT     memory task T                   every TR, events attached
    memoryP     memory task P                   every TR, events attached
    localiser   category blocks                 every TR, block label attached

The mask, the detrend and the smoothing are the same as in training. There is
    python decode.py --subject 06 --roi cortex
    python decode.py --subject 06 --roi hippocampus --tasks rest localiser

Outputs, next to the classifiers:
    decoding/rest/pre_probabilities.csv
    decoding/rest/pre_decision.csv
    decoding/memoryT/<file>_probabilities.csv
    decoding/memoryP/...
    decoding/localiser/...
    decoding/status.csv
"""


from __future__ import annotations
import time
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
import pandas as pd
import common as c
import nibabel as nib
import json

def write_tables(folder, stem, signal, classifiers, tr, meta, columns=None):
    """One probability table and one decision-function table.

    ``meta`` is one value per scan (subject, run, file). ``columns`` is one value per TR
    (the event on screen, the localiser block).
    """
    proba, decision = c.score_matrix(signal, classifiers)
    targets = list(classifiers)
    base = pd.DataFrame({"TR": np.arange(signal.shape[0], dtype=int)})
    base["time"] = base["TR"] * float(tr)
    info = pd.DataFrame({key: [value] * len(base) for key, value in meta.items()})
    pieces_tail = [info]
    if columns:
        pieces_tail.append(pd.DataFrame(columns).reset_index(drop=True))
    folder.mkdir(parents=True, exist_ok=True)
    proba_path = folder / f"{stem}_probabilities.csv"
    decision_path = folder / f"{stem}_decision.csv"
    pd.concat([base, pd.DataFrame(proba, columns=targets), *pieces_tail], axis=1).to_csv(proba_path, index=False)
    pd.concat([base, pd.DataFrame(decision, columns=targets), *pieces_tail], axis=1).to_csv(decision_path, index=False)
    return proba_path, decision_path


def event_columns(events, n_rows, tr, delay, columns):
    """Value of each event column at each TR, after the same HRF shift as training."""
    times = np.arange(n_rows) * float(tr)
    index = np.full(n_rows, -1, dtype=int)
    events = events.reset_index(drop=True)
    for i, event in events.iterrows():
        start = float(event["onset"]) + float(delay)
        stop = start + float(event["duration"])
        index[(times >= start) & (times < stop)] = i
    out = {}
    for column in columns:
        if column not in events.columns:
            continue
        values = events[column].reindex(index)
        out[f"event_{column}"] = values.to_numpy()
    return out


def memory_truth(task, extra, targets):
    """Category on screen during memoryP image / question TRs. Empty otherwise."""
    truth = np.full(len(next(iter(extra.values()))) if extra else 0, "", dtype=object)
    if task != "memoryP" or "event_category" not in extra or "event_trial_type" not in extra:
        return truth
    category = pd.Series(extra["event_category"]).astype(str).str.lower()
    trial = pd.Series(extra["event_trial_type"]).astype(str).str.lower()
    shown = trial.isin(["image_display", "memory_question"]) & category.isin(targets)
    truth[shown.to_numpy()] = category[shown].to_numpy()
    return truth


def decode_one(masker, scan, classifiers, config, task_dir, stem, meta, n_keep=None):
    delay = float(config["hrf_delay"])
    tr = float(config["tr"])
    signal, total = c.extract(masker, scan["bold"], n_keep=n_keep)
    if n_keep is not None and int(n_keep) < total:
        print(f"  {scan['role']}: keeping the first {signal.shape[0]} of {total} volumes", flush=True)
    extra = {}
    events_file = c.events_path(config, scan["bold"])
    if scan["task"] != config["rest_task"] and not events_file.is_file():
        print(f"  {scan['role']}: no events file, decoding every TR without labels", flush=True)
    if events_file.is_file() and scan["task"] != config["rest_task"]:
        events = pd.read_csv(events_file, sep="\t")
        if scan["task"] == "localiser":
            blocks = c.localiser_blocks(events, config["categories"])
            labels, block_ids = c.label_volumes(blocks, signal.shape[0], tr, delay, config["categories"], config["no_task"])
            extra["true_label"] = labels
            extra["block_id"] = block_ids
        else:
            extra = event_columns(events, signal.shape[0], tr, delay, ["trial_type", "category", "hotel_id"])
            extra["true_label"] = memory_truth(scan["task"], extra, config["targets"])
    meta = dict(meta)
    meta["n_volumes_in_file"] = total
    meta["n_TRs_decoded"] = int(signal.shape[0])
    if scan.get("note"):
        meta["note"] = scan["note"]
    proba_path, _ = write_tables(task_dir, stem, signal, classifiers, tr, meta, columns=extra or None)
    note = f"  ({scan['note']})" if scan.get("note") else ""
    print(f"  {scan['role']}: {signal.shape[0]} TRs -> {proba_path.name}{note}", flush=True)
    return {
        "task": scan["task"],
        "role": scan["role"],
        "bold": scan["bold"].name,
        "status": "decoded",
        "reason": scan.get("note") or "",
        "n_TRs": int(signal.shape[0]),
        "probabilities": str(proba_path),
    }


def already_done(proba_path, decision_path, overwrite):
    return (not overwrite) and proba_path.is_file() and decision_path.is_file()


def decode_subject(config, subject, roi, tasks, overwrite=False, roles=None):
    t0 = time.time()
    subject = c.subject_id(subject)
    roi = c.roi_name(roi)
    tasks = list(tasks or config["decode_tasks"])
    folder = c.output_dir(config, subject, roi)
    run_config = folder / "run_config.json"
    if not run_config.is_file():
        raise FileNotFoundError(f"No trained decoder in {folder}. Run train.py first.")
    stored = json_load(run_config)
    if stored.get("high_pass") != c.high_pass_hz(config):
        raise RuntimeError(
            f"Saved decoder high_pass is {stored.get('high_pass')}, current config is {c.high_pass_hz(config)} Hz. "
            "Refit with train.py before decoding."
        )
    if c.smoothing_fwhm({"smoothing_fwhm": stored.get("smoothing_fwhm")}) != c.smoothing_fwhm(config):
        raise RuntimeError(
            f"Saved decoder smoothing_fwhm is {stored.get('smoothing_fwhm')}, current config is {config.get('smoothing_fwhm')}. "
            "Decode with the same smoothing as training."
        )
    if float(stored.get("svc_C")) != float(config["svc_C"]):
        raise RuntimeError(
            f"Saved decoder svc_C is {stored.get('svc_C')}, current config is {config['svc_C']}. "
            "Decode the matching folder."
        )
    targets = list(stored["targets"])
    classifiers = c.load_classifiers(folder, subject, roi, targets)
    mask_file = c.mask_path(config, subject, roi)
    if not mask_file.is_file():
        raise FileNotFoundError(f"Mask not found: {mask_file}")
    mask_img = nib.load(mask_file)
    masker = c.make_masker(mask_img, config)
    # Count voxels the masker keeps. int(sum) is one short when resampled
    # mask values are stored just below 1.
    n_mask = int((np.asanyarray(masker.mask_img_.dataobj) > 0).sum())
    if n_mask != int(stored["n_voxels"]):
        raise ValueError(
            f"Mask {mask_file.name} has {n_mask} voxels, the trained decoder has {stored['n_voxels']}"
        )

    print(f"sub-{subject}  {roi}  {c.experiment_name(config)}  tasks: {', '.join(tasks)}", flush=True)
    rows = []
    root = folder / "decoding"
    for task in tasks:
        c.log(t0, f"--- {task} ---")
        if task == config["rest_task"] or task == "rest":
            scans = c.rest_scans(config, subject)
        else:
            scans = c.discover_scans(config, subject, task)
        if not scans:
            print(f"  no {task} scan for sub-{subject}", flush=True)
            rows.append({"task": task, "role": "", "bold": "", "status": "skipped", "reason": "no file", "n_TRs": 0, "probabilities": ""})
            continue
        for scan in scans:
            if roles and str(scan.get("role") or "") not in roles:
                continue
            stem = scan["role"] if task == "rest" else scan["bold"].name.replace("_on_video1.nii.gz", "")
            task_dir = root / ("rest" if task == "rest" else task)
            proba_path = task_dir / f"{stem}_probabilities.csv"
            decision_path = task_dir / f"{stem}_decision.csv"
            if scan["bold"] is None:
                print(f"  {scan['role']}: skipped, {scan['note']}", flush=True)
                rows.append({"task": task, "role": scan["role"], "bold": "", "status": "skipped", "reason": scan["note"], "n_TRs": 0, "probabilities": ""})
                continue
            if already_done(proba_path, decision_path, overwrite):
                print(f"  {scan['role']}: already decoded ({proba_path.name})", flush=True)
                rows.append({"task": task, "role": scan["role"], "bold": scan["bold"].name, "status": "kept", "reason": "outputs already present", "n_TRs": "", "probabilities": str(proba_path)})
                continue
            n_keep = scan.get("n_volumes_keep") if task == "rest" else None
            meta = {
                "subject": f"sub-{subject}",
                "roi": roi,
                "experiment": c.experiment_name(config),
                "session": f"ses-{scan['session']}",
                "task": scan["task"],
                "run": scan["run"],
                "role": scan["role"],
                "bold_file": scan["bold"].name,
            }
            try:
                rows.append(decode_one(masker, scan, classifiers, config, task_dir, stem, meta, n_keep=n_keep))
            except Exception as exc:
                print(f"  {scan['role']}: skipped, {exc}", flush=True)
                rows.append({"task": task, "role": scan["role"], "bold": scan["bold"].name, "status": "skipped", "reason": str(exc), "n_TRs": 0, "probabilities": ""})

    root.mkdir(parents=True, exist_ok=True)
    status_path = root / "status.csv"
    new = pd.DataFrame(rows)
    if status_path.is_file():
        old = pd.read_csv(status_path, dtype=str).fillna("")
        if roles:
            drop = old["task"].isin(tasks) & old["role"].isin(roles)
            old = old[~drop]
        else:
            old = old[~old["task"].isin(tasks)]
        new = pd.concat([old, new.astype(str)], ignore_index=True)
    new.to_csv(status_path, index=False)
    print(new.to_string(index=False), flush=True)
    c.log(t0, f"Done decoding sub-{subject} {roi} -> {root}")
    return root


def json_load(path):
    return json.loads(Path(path).read_text())

def parse_args():
    parser = ArgumentParser(description="Apply a trained one-vs-rest decoder to rest, memory and localiser scans.")
    parser.add_argument("--config", default=str(Path(__file__).resolve().parent/ "config.json"))
    parser.add_argument("--subject", required=True)
    parser.add_argument("--roi", required=True, help="cortex or hippocampus")
    parser.add_argument("--tasks", nargs="+", default=None, help="Default: decode_tasks in the config")
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--high-pass-period", type=float, default=None, help="Seconds. 0 turns the high-pass off. Default: the config value.")
    parser.add_argument("--smoothing-fwhm", type=float, default=None, help="FWHM in mm. 0 turns smoothing off. Must match training.")
    parser.add_argument("--svc-C", type=float, default=None, help="SVC penalty C. Default: the config value. Must match the trained folder.")
    parser.add_argument("--mask-suffix", default=None, help="Use sub-XX_<roi>_mask_<suffix>.nii.gz. Example: new. Must match training.")
    parser.add_argument("--mask-stem", default=None, help="Must match training. MTL selects sub-XX_MTL_mask.nii.gz.")
    parser.add_argument("--label-events", default=None, choices=["video", "question"], help="Must match training. question selects the _qst folder.")
    parser.add_argument("--solver", default=None, choices=["libsvm", "liblinear"], help="Must match training. liblinear selects the _liblinear folder.")
    parser.add_argument("--scheme", default=None, choices=["ovr", "multiclass"], help="Must match training. multiclass selects the _multiclass folder.")
    parser.add_argument("--roles", nargs="+", default=None, help="Rest roles to decode, for example pre. Other roles already written are left in place.")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    config = c.load_config(args.config)
    if args.output_root:
        config["output_root"] = args.output_root
    if args.high_pass_period is not None:
        config["high_pass_period_sec"] = args.high_pass_period
    if args.smoothing_fwhm is not None:
        config["smoothing_fwhm"] = args.smoothing_fwhm
    if args.svc_C is not None:
        config["svc_C"] = args.svc_C
    if args.mask_suffix:
        config["mask_suffix"] = args.mask_suffix
    if args.mask_stem:
        config["mask_stem"] = args.mask_stem
    if args.label_events:
        config["label_events"] = args.label_events
    if args.solver:
        config["svc_solver"] = args.solver
    if args.scheme:
        config["scheme"] = args.scheme
    decode_subject(config, args.subject, args.roi, args.tasks, overwrite=args.overwrite, roles=args.roles)


if __name__ == "__main__":
    main()
