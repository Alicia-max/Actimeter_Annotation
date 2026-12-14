#!/usr/bin/env python
"""Apply the fitted binary decoders to the fMRI scans of a subject.

Tasks (``--tasks`` of binary_decoder.py, default: all):

    rest                      pre / post / post_second rest scans          (heatmaps)
    memoryT                   memory retrieval task T                       (time series)
    memoryP                   memory retrieval task P                       (time series)
    localiser                 functional localiser, image category blocks   (time series)
    memory_encoding_question  memory questions of the video runs            (time series)

For every scan, in this order:

  1. check that the preprocessed BOLD (au*_bold) and its motion file are there
     (events too when the task needs them), and that the scan has its own mask;
  2. open the scan's own mask and check it sits on the training voxel grid; the share of
     decoder voxels it covers is reported, and a low share does not drop the scan;
  3. extract the decoder voxels exactly as in training (smoothing, detrending, motion
     regression on the whole scan; voxels outside the scan's own mask are filled with the
     training mean);
  4. write predict_proba and decision_function of every classifier at every TR.

Outputs (``<output_dir>`` = ``<root>/<roi>/<experiment>/sub-XX``):

    decoding/<task>/<scan>[_desc-X]_probabilities.csv       P(category), Platt-calibrated
    decoding/<task>/<scan>[_desc-X]_decision_function.csv   signed distance to the hyperplane
    decoding/video/...desc-heldout...                       leave-one-hotel-out predictions of the
                                                            training scans (written by training)
    decoding/decoding_status.csv                            one row per scan: found files, coverage,
                                                            TRs decoded or the reason it was skipped
    decoding/decoding_config.json
    masks/sub-XX_roi-<roi>_task-<task>_desc-<role>_mask.nii.gz
                                                            the mask used for that task (also copied to
                                                            onevsrest_decoder)
    resting/pre_probabilities.csv                           rest scores in the onevsrest layout
    resting/post_probabilities.csv
    resting/post_second_probabilities.csv
    figures/<task>/...                                      see figures.py
    evaluation/<tag>_decoding-<task>_*.csv                  evidence tables of the labelled tasks

Each CSV has ``TR, time`` (seconds), one column per category, then ``subject, roi,
experiment, session, task, run, scan, role`` and, when relevant, ``framewise_displacement``,
``true_label`` (face / landscape / sport / room periods, HRF-shifted), ``hotel_id`` and
the ``event_*`` columns of the task.

Scans whose outputs already exist are not decoded again unless ``overwrite`` is set.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import nibabel as nib
import numpy as np
import pandas as pd

import decoder as dec
import figures as fig
import scans as sc

TASKS = ("rest", "memoryT", "memoryP", "localiser", "memory_encoding_question")
LOCALISER_CATEGORIES = dec.ALWAYS_REQUIRED_TARGETS
STATUS_COLUMNS = [
    "task", "scan", "role", "bold_found", "motion_found", "events_found", "mask_found",
    "status", "reason", "mask_coverage", "n_decoder_voxels", "n_TRs_in_scan", "n_TRs_decoded",
    "probabilities_file",
]


# ---------------------------------------------------------------- classifiers

def targets_for(categories):
    """Categories that get a classifier in this experiment (map never does)."""
    missing = [t for t in dec.ALWAYS_REQUIRED_TARGETS if t not in categories]
    if missing:
        raise ValueError(f"Targets {missing} are not labelled in this experiment (categories: {categories})")
    return [t for t in dec.TARGET_CATEGORIES if t in categories]


def usable_targets(candidates, y, hotels):
    """Targets that can be trained on these labels, and the reason for each one that cannot.

    face / landscape / sport / room are mandatory. ``no-task`` is skipped when the subject has no
    such TR (some subjects have 4 s ``rest`` events, not 10 s ones). A kept target must be present
    in at least two hotels, otherwise a leave-one-hotel-out fold would have no positive example.
    """
    y, hotels = np.asarray(y).astype(str), np.asarray(hotels)
    kept, dropped = [], {}
    for target in candidates:
        n_hotels = int(len(np.unique(hotels[y == target])))
        if n_hotels >= 2:
            kept.append(target)
        elif target in dec.ALWAYS_REQUIRED_TARGETS:
            raise ValueError(f"{target!r} is labelled in {n_hotels} hotel(s); leave-one-hotel-out needs at least 2")
        else:
            dropped[target] = f"labelled in {n_hotels} hotel(s) (needs >= 2)" if n_hotels else "no such TR in the training scans"
    return kept, dropped


def trained_targets(output_dir, spec):
    """Targets that were actually trained (run_config.json), else every candidate of the experiment."""
    path = Path(output_dir) / "run_config.json"
    if path.exists():
        stored = json.loads(path.read_text()).get("targets")
        if stored:
            return list(stored)
    return targets_for(spec["categories"])


def classifier_path(output_dir, tag, target):
    return Path(output_dir) / "classifiers" / f"{tag}_category-{target}_classifier.joblib"


def load_classifiers(output_dir, tag, targets):
    paths = {t: classifier_path(output_dir, tag, t) for t in targets}
    missing = [str(path) for path in paths.values() if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing fitted classifiers:\n  " + "\n  ".join(missing))
    return {t: joblib.load(path) for t, path in paths.items()}


def score(X, classifiers):
    """(probabilities, decision values), both (n_TRs, n_categories) in the order of ``classifiers``."""
    proba = np.column_stack([clf.positive_proba(X) for clf in classifiers.values()])
    decision = np.column_stack([clf.decision_function(X) for clf in classifiers.values()])
    return proba, decision


# ---------------------------------------------------------------- context

class Decoding:
    def __init__(self, subject, config, spec, output_dir, classifiers, feature_mask_img, zoom_group, t0, overwrite=False):
        self.subject = subject
        self.config = config
        self.spec = spec
        self.classifiers = classifiers
        self.targets = list(classifiers)
        self.tr = float(config["tr"])
        self.delay = float(spec["hrf_delay"])
        self.feature_mask_img = feature_mask_img
        self.n_voxels = int((np.asarray(feature_mask_img.dataobj) > 0).sum())
        self.masker = dec.make_masker(
            feature_mask_img,
            tr=self.tr,
            smoothing_fwhm=float(config["smoothing_fwhm"]),
            detrend=bool(config.get("detrend", True)),
        )
        # Every classifier is fitted on the same X, so they share one scaler mean.
        self.feature_mean = classifiers[self.targets[0]].mean_
        self.fd_threshold = dec.fd_threshold_for(config)
        self.output_dir = Path(output_dir)
        self.root = self.output_dir / "decoding"
        self.fig_root = self.output_dir / "figures"
        self.eval_dir = self.output_dir / "evaluation"
        self.root.mkdir(parents=True, exist_ok=True)
        self.tag = dec.model_tag(config, subject, spec)
        self.zoom_group = zoom_group
        self.fig_title = dec.figure_subject_title(subject, zoom_group)
        self.t0 = t0
        self.overwrite = overwrite
        self.rows = []
        self.previous = self._read_status()

    # ---- bookkeeping
    def _read_status(self):
        path = self.root / "decoding_status.csv"
        if not path.exists():
            return pd.DataFrame(columns=STATUS_COLUMNS)
        return pd.read_csv(path, dtype=str).fillna("").reindex(columns=STATUS_COLUMNS, fill_value="")

    def task_dir(self, task):
        path = self.root / task
        path.mkdir(parents=True, exist_ok=True)
        return path

    def fig_dir(self, task):
        path = self.fig_root / task
        path.mkdir(parents=True, exist_ok=True)
        return path

    def log(self, message):
        dec.log(self.t0, message)

    def record(self, task, scan, status, reason="", **extra):
        row = {"task": task, "status": status, "reason": reason, "n_decoder_voxels": self.n_voxels}
        if scan is not None:
            row.update(scan=scan.name, role=scan.role, **sc.scan_flags(scan))
        row.update(extra)
        self.rows.append(row)

    def skip(self, task, scan, reason):
        print(f"  [{task}] {scan.name if scan is not None else ''}: skipped, {reason}", flush=True)
        self.record(task, scan, "skipped", str(reason))

    def reuse(self, task, scan, paths):
        """True when every output of this scan exists (and ``overwrite`` is off): its previous status row is kept."""
        if self.overwrite or not all(Path(path).exists() for path in paths):
            return False
        old = self.previous[(self.previous["task"] == task) & (self.previous["scan"] == scan.name)]
        row = old.iloc[-1].to_dict() if len(old) else {"task": task, "scan": scan.name, "role": scan.role, "status": "decoded"}
        row["reason"] = row.get("reason", "") or "outputs already present, not recomputed"
        self.rows.append(row)
        print(f"  [{task}] {scan.name}: outputs already present, not recomputed (--overwrite to redo)", flush=True)
        return True

    def open_scan(self, scan, need_events=False):
        """Check the files, open the scan with its own mask. Raises ScanSkip with the reason."""
        data = sc.load_scan(scan, need_events=need_events)
        limit = rest_volume_limit(self.config, self.subject)
        if scan.task == self.config.get("rest_task", "rest") and limit and data.n_volumes > limit:
            print(f"  [{scan.role}] {scan.name}: shortening {data.n_volumes} TRs to {limit}", flush=True)
            data = data.cropped(limit)
        own_mask = sc.load_roi_mask(scan, data.img, check_grid=False)
        data, own_mask, moved = sc.place_on_grid(data, own_mask, self.feature_mask_img)
        covered = sc.covered_columns(self.feature_mask_img, own_mask)
        coverage = float(covered.mean())
        where = "moved onto the training grid" if moved else "on the training grid"
        print(
            f"  [{scan.role}] {scan.name}: {data.n_volumes} TRs, {where}, "
            f"own mask covers {coverage:.1%} of the decoder voxels",
            flush=True,
        )
        return data, covered, coverage

    def extract(self, data, kept_tr, covered):
        return sc.extract_features(data, kept_tr, self.masker, covered, self.feature_mean)

    # ---- outputs
    def identifiers(self, scan):
        return {
            "subject": f"sub-{self.subject}", "roi": self.config["roi"], "experiment": self.spec["name"],
            "session": f"ses-{scan.session}", "task": scan.task,
            "run": "" if scan.run is None else scan.run, "scan": scan.name, "role": scan.role,
        }

    def output_paths(self, task, scan, desc=None):
        stem = scan.name if desc is None else f"{scan.name}_desc-{desc}"
        folder = self.task_dir(task)
        return folder / f"{stem}_probabilities.csv", folder / f"{stem}_decision_function.csv"

    def write_scores(self, task, scan, X, kept_tr, extra=None, desc=None):
        """Score ``X`` with every classifier and write the probability and decision-function tables."""
        proba, decision = score(X, self.classifiers)
        base = pd.DataFrame({"TR": np.asarray(kept_tr, dtype=int)})
        base["time"] = base["TR"] * self.tr
        meta = pd.DataFrame({k: [v] * len(base) for k, v in self.identifiers(scan).items()})
        if extra is not None:
            meta = pd.concat([meta, pd.DataFrame(extra)], axis=1)
        proba_path, decision_path = self.output_paths(task, scan, desc)
        frames = []
        for values, path in ((proba, proba_path), (decision, decision_path)):
            table = pd.concat([base, pd.DataFrame(values, columns=self.targets), meta], axis=1)
            table.to_csv(path, index=False)
            frames.append(table)
        return frames[0], proba_path

    def relative(self, path):
        return str(Path(path).relative_to(self.output_dir))

    def write_status(self, tasks):
        path = self.root / "decoding_status.csv"
        new = pd.DataFrame(self.rows, columns=None if self.rows else STATUS_COLUMNS)
        for column in STATUS_COLUMNS:
            if column not in new.columns:
                new[column] = ""
        new = new[STATUS_COLUMNS].fillna("").astype(str)
        old = self.previous
        old = old[~old["task"].isin(tasks)]
        new = pd.concat([old[STATUS_COLUMNS], new], ignore_index=True)
        new["_order"] = new["task"].map({task: i for i, task in enumerate(TASKS)}).fillna(len(TASKS))
        new = new.sort_values(["_order", "scan"], kind="stable")[STATUS_COLUMNS]
        new.to_csv(path, index=False)
        print(new[["task", "scan", "status", "mask_coverage", "n_TRs_decoded", "reason"]].to_string(index=False), flush=True)
        return path


# ---------------------------------------------------------------- summaries

def evidence_by_category(table, targets):
    """Mean P(true category) vs mean P(the other classifiers) over the TRs of each true category."""
    rows = []
    true = table["true_label"].astype(str)
    for target in targets:
        hit = true == target
        if not hit.any():
            continue
        others = [c for c in targets if c != target]
        rows.append({
            "true_category": target,
            "n_TRs": int(hit.sum()),
            "mean_p_true": float(table.loc[hit, target].mean()),
            "mean_p_others": float(table.loc[hit, others].to_numpy().mean()) if others else float("nan"),
        })
    return pd.DataFrame(rows)


def evidence_by_event(table, targets):
    """One row per labelled block / question: mean probabilities over its TRs."""
    rows = []
    labelled = table[table["true_label"].astype(str).isin(targets)]
    for (scan, hotel_id, true_label), part in labelled.groupby(["scan", "hotel_id", "true_label"], sort=False):
        row = {"scan": scan, "hotel_id": int(hotel_id), "true_label": str(true_label), "n_TRs": int(len(part))}
        for target in targets:
            row[target] = float(part[target].mean())
        row["p_true"] = row[str(true_label)]
        others = [t for t in targets if t != true_label]
        row["p_others"] = float(part[others].to_numpy().mean())
        rows.append(row)
    return pd.DataFrame(rows)


def annotate_events(table, events, delay):
    """Add the event on screen at each TR (shifted by the HRF delay, as in training) as ``event_*`` columns."""
    events = events.reset_index(drop=True)
    times = table["time"].to_numpy()
    index = np.full(len(table), -1, dtype=int)
    for i, event in events.iterrows():
        start = float(event["onset"]) + float(delay)
        stop = start + float(event["duration"])
        index[(times >= start) & (times < stop)] = i
    out = table.copy()
    for column in events.columns:
        if str(column).startswith("Unnamed") or column == "stim_file":
            continue
        out[f"event_{column}"] = events[column].reindex(index).to_numpy()
    return out


def memory_truth(task, table):
    """Ground-truth category of each TR of a memory task when the events state it (memoryP); else empty."""
    truth = pd.Series("", index=table.index)
    if task == "memoryP" and {"event_category", "event_trial_type"} <= set(table.columns):
        category = table["event_category"].astype(str).str.lower()
        shown = table["event_trial_type"].astype(str).isin(["image_display", "memory_question"])
        valid = category.isin(dec.ALWAYS_REQUIRED_TARGETS) & shown
        truth[valid] = category[valid]
    return truth


def mean_by_event_type(table, targets):
    keys = [c for c in ("event_trial_type", "event_category") if c in table.columns]
    if not keys:
        return pd.DataFrame()
    grouped = table.groupby(keys, dropna=False)
    summary = grouped[list(targets)].mean()
    summary.insert(0, "n_TRs", grouped.size())
    return summary.reset_index()


def timeseries_figure(dc, table, task, scan, desc=None):
    stem = scan.name if desc is None else f"{scan.name}_desc-{desc}"
    figure = fig.plot_timeseries(
        table, dc.targets, dc.tr, title=f"{dc.fig_title}  ·  {task}  ·  {scan.name}",
        subtitle=f"{dc.config['roi']} decoder  ·  {dc.spec['name']}",
    )
    return fig.save(figure, dc.fig_dir(task) / f"{stem}_timeseries.png")


def figure_path(dc, task, scan, desc=None):
    stem = scan.name if desc is None else f"{scan.name}_desc-{desc}"
    return dc.fig_dir(task) / f"{stem}_timeseries.png"


# ---------------------------------------------------------------- tasks

def decode_rest(dc):
    task = "rest"
    scans_ = sc.rest_scans(dc.config, dc.subject)
    if not scans_:
        dc.record(task, None, "skipped", "no runs_resting_state entry for this subject")
        print(f"  [{task}] no runs_resting_state entry for sub-{dc.subject}", flush=True)
        return
    available = {}
    for scan in scans_:
        proba_path, _ = dc.output_paths(task, scan)
        if dc.reuse(task, scan, dc.output_paths(task, scan)):
            write_resting_probabilities(dc.output_dir, dc.config, dc.subject, scan, pd.read_csv(proba_path))
            available[scan.role] = proba_path
            continue
        try:
            data, covered, coverage = dc.open_scan(scan)
        except sc.ScanSkip as exc:
            dc.skip(task, scan, exc)
            continue
        kept_tr = np.flatnonzero(data.fd < dc.fd_threshold)
        base = dict(mask_coverage=f"{coverage:.4f}", n_TRs_in_scan=data.n_volumes)
        if not len(kept_tr):
            dc.record(task, scan, "skipped", f"no TR below FD {dc.fd_threshold}", **base, n_TRs_decoded=0)
            continue
        X = dc.extract(data, kept_tr, covered)
        table, proba_path = dc.write_scores(task, scan, X, kept_tr, extra={"framewise_displacement": data.fd[kept_tr]})
        write_resting_probabilities(dc.output_dir, dc.config, dc.subject, scan, table)
        available[scan.role] = proba_path
        dc.record(task, scan, "decoded", **base, n_TRs_decoded=len(kept_tr), probabilities_file=dc.relative(proba_path))
        print(f"  [{task}] {scan.name}: {len(kept_tr)}/{data.n_volumes} TRs decoded", flush=True)
    if available:
        frames = {role: pd.read_csv(path) for role, path in available.items()}
        names = list(dc.config.get("rest_names", ["pre", "post", "post_second"]))
        figure = fig.plot_heatmaps(
            frames, dc.targets, dc.tr, zoom_group=dc.zoom_group, names=names,
            title=f"{dc.fig_title}  ·  rest  ·  {dc.config['roi']} decoder  ·  {dc.spec['name']}",
        )
        fig.save(figure, dc.fig_dir(task) / f"{dc.tag}_task-rest_heatmap.png")


def decode_memory(dc, task):
    scans_ = sc.discover_scans(dc.config, dc.subject, task)
    if not scans_:
        dc.record(task, None, "skipped", "no preprocessed scan found")
        print(f"  [{task}] no preprocessed scan found for sub-{dc.subject}", flush=True)
        return
    for scan in scans_:
        if dc.reuse(task, scan, [*dc.output_paths(task, scan), figure_path(dc, task, scan)]):
            continue
        try:
            data, covered, coverage = dc.open_scan(scan, need_events=True)
        except sc.ScanSkip as exc:
            dc.skip(task, scan, exc)
            continue
        kept_tr = np.flatnonzero(data.fd < dc.fd_threshold)
        base = dict(mask_coverage=f"{coverage:.4f}", n_TRs_in_scan=data.n_volumes)
        if not len(kept_tr):
            dc.record(task, scan, "skipped", f"no TR below FD {dc.fd_threshold}", **base, n_TRs_decoded=0)
            continue
        X = dc.extract(data, kept_tr, covered)
        annotated = annotate_events(
            pd.DataFrame({"TR": kept_tr, "time": kept_tr * dc.tr}),
            pd.read_csv(scan.events_path, sep="\t"), dc.delay,
        ).drop(columns=["TR", "time"])
        annotated.insert(0, "framewise_displacement", data.fd[kept_tr])
        annotated.insert(1, "true_label", memory_truth(task, annotated).to_numpy())
        table, proba_path = dc.write_scores(task, scan, X, kept_tr, extra=annotated.reset_index(drop=True))
        summary = mean_by_event_type(table, dc.targets)
        if len(summary):
            dc.eval_dir.mkdir(parents=True, exist_ok=True)
            summary.to_csv(dc.eval_dir / f"{dc.tag}_decoding-{task}_{scan.name}_evidence_by_event_type.csv", index=False)
        timeseries_figure(dc, table, task, scan)
        dc.record(task, scan, "decoded", **base, n_TRs_decoded=len(kept_tr), probabilities_file=dc.relative(proba_path))
        print(f"  [{task}] {scan.name}: {len(kept_tr)}/{data.n_volumes} TRs decoded", flush=True)


def remap_localiser_events(events):
    """Collapse localiser ``image_display`` rows into category blocks.

    Events files use ``trial_type=image_display`` plus a ``category`` column.
    Consecutive images of the same category (a localiser block) become one
    delayed-boxcar event labelled landscape / sport / face / room.
    """
    rows = []
    current = None
    block_id = 1
    for _, event in events.iterrows():
        trial_type = str(event.get("trial_type", "")).strip().lower()
        category = str(event.get("category", "")).strip().lower()
        if trial_type != "image_display" or category not in LOCALISER_CATEGORIES:
            continue
        onset = float(event["onset"])
        stop = onset + float(event["duration"])
        if current is None:
            current = {"onset": onset, "stop": stop, "trial_type": category, "hotel_id": block_id}
        elif category == current["trial_type"]:
            current["stop"] = stop
        else:
            current["duration"] = current["stop"] - current["onset"]
            rows.append({key: current[key] for key in ("onset", "duration", "trial_type", "hotel_id")})
            block_id += 1
            current = {"onset": onset, "stop": stop, "trial_type": category, "hotel_id": block_id}
    if current is not None:
        current["duration"] = current["stop"] - current["onset"]
        rows.append({key: current[key] for key in ("onset", "duration", "trial_type", "hotel_id")})
    return pd.DataFrame(rows)


def write_evidence(dc, task, tables):
    """Evidence tables of a labelled task (all its scans together) into evaluation/."""
    if not tables:
        return
    everything = pd.concat(tables, ignore_index=True)
    dc.eval_dir.mkdir(parents=True, exist_ok=True)
    summary = evidence_by_category(everything, dc.targets)
    summary.to_csv(dc.eval_dir / f"{dc.tag}_decoding-{task}_evidence_by_category.csv", index=False)
    evidence_by_event(everything, dc.targets).to_csv(dc.eval_dir / f"{dc.tag}_decoding-{task}_evidence_by_event.csv", index=False)
    print(summary.round(3).to_string(index=False), flush=True)


def decode_localiser(dc):
    task = "localiser"
    scans_ = sc.discover_scans(dc.config, dc.subject, "localiser")
    if not scans_:
        dc.record(task, None, "skipped", "no preprocessed scan found")
        print(f"  [{task}] no preprocessed scan found for sub-{dc.subject}", flush=True)
        return
    tables = []
    for scan in scans_:
        paths = [*dc.output_paths(task, scan), figure_path(dc, task, scan)]
        if dc.reuse(task, scan, paths):
            tables.append(pd.read_csv(paths[0]))
            continue
        try:
            data, covered, coverage = dc.open_scan(scan, need_events=True)
            events = remap_localiser_events(pd.read_csv(scan.events_path, sep="\t"))
            if events.empty:
                raise sc.ScanSkip("no labelled events")
        except sc.ScanSkip as exc:
            dc.skip(task, scan, exc)
            continue
        labels, category_mask, hotels, _ = sc.scan_labels(
            data, dc.config, dc.spec, "simple_labelling", events=events, categories=LOCALISER_CATEGORIES)
        kept_tr = np.flatnonzero(data.fd < dc.fd_threshold)
        base = dict(mask_coverage=f"{coverage:.4f}", n_TRs_in_scan=data.n_volumes)
        if not len(kept_tr):
            dc.record(task, scan, "skipped", f"no TR below FD {dc.fd_threshold}", **base, n_TRs_decoded=0)
            continue
        X = dc.extract(data, kept_tr, covered)
        extra = {
            "framewise_displacement": data.fd[kept_tr],
            "true_label": np.where(category_mask[kept_tr], labels[kept_tr], ""),
            "hotel_id": np.where(category_mask[kept_tr], hotels[kept_tr], -1),
        }
        table, proba_path = dc.write_scores(task, scan, X, kept_tr, extra=extra)
        timeseries_figure(dc, table, task, scan)
        tables.append(table)
        dc.record(task, scan, "decoded", **base, n_TRs_decoded=len(kept_tr), probabilities_file=dc.relative(proba_path))
        print(f"  [{task}] {scan.name}: {len(kept_tr)}/{data.n_volumes} TRs decoded "
              f"({int(category_mask[kept_tr].sum())} in a labelled block)", flush=True)
    write_evidence(dc, task, tables)


def decode_questions(dc):
    """Memory questions of the video runs: only the question TRs, read with each run's own mask."""
    task = "memory_encoding_question"
    desc = "question"
    tables = []
    for scan in sc.video_scans(dc.config, dc.subject):
        paths = [*dc.output_paths(task, scan, desc), figure_path(dc, task, scan, desc)]
        if dc.reuse(task, scan, paths):
            tables.append(pd.read_csv(paths[0]))
            continue
        try:
            data, covered, coverage = dc.open_scan(scan, need_events=True)
        except sc.ScanSkip as exc:
            dc.skip(task, scan, exc)
            continue
        part = sc.labelled_samples(data, dc.config, dc.spec, "question_labelling", dc.masker, covered, dc.feature_mean)
        base = dict(mask_coverage=f"{coverage:.4f}", n_TRs_in_scan=data.n_volumes)
        if not len(part["kept_tr"]):
            dc.record(task, scan, "skipped", "no labelled TR left after labelling / FD filtering", **base, n_TRs_decoded=0)
            continue
        extra = {"framewise_displacement": part["fd"], "true_label": part["y"], "hotel_id": part["hotel_id"]}
        table, proba_path = dc.write_scores(task, scan, part["X"], part["kept_tr"], extra=extra, desc=desc)
        timeseries_figure(dc, table, task, scan, desc)
        tables.append(table)
        dc.record(task, scan, "decoded", **base, n_TRs_decoded=len(table), probabilities_file=dc.relative(proba_path))
        print(f"  [{task}] {scan.name}: {len(table)} question TRs decoded", flush=True)
    write_evidence(dc, task, tables)


DECODERS = {
    "rest": decode_rest,
    "memoryT": lambda dc: decode_memory(dc, "memoryT"),
    "memoryP": lambda dc: decode_memory(dc, "memoryP"),
    "localiser": decode_localiser,
    "memory_encoding_question": decode_questions,
}


def write_heldout_video(output_dir, config, spec, subject, scans_, predictions, targets, zoom_group=None):
    """Leave-one-hotel-out predictions of the training scans as decoding/video + figures/video.

    These are the only predictions on the training scans that are not in-sample: every TR is
    scored by classifiers that never saw its hotel. Labelled TRs only; other TRs have no prediction.
    """
    tr = float(config["tr"])
    tag = dec.model_tag(config, subject, spec)
    out = Path(output_dir)
    (out / "decoding" / "video").mkdir(parents=True, exist_ok=True)
    title = dec.figure_subject_title(subject, zoom_group)
    for scan in scans_:
        part = predictions[predictions["scan"] == scan.name]
        if part.empty:
            continue
        base = pd.DataFrame({"TR": part["TR"].to_numpy(dtype=int)})
        base["time"] = base["TR"] * tr
        meta = pd.DataFrame({
            "subject": f"sub-{subject}", "roi": config["roi"], "experiment": spec["name"],
            "session": f"ses-{scan.session}", "task": scan.task, "run": "" if scan.run is None else scan.run,
            "scan": scan.name, "role": scan.role,
            "true_label": part["true_label"].to_numpy(), "hotel_id": part["hotel_id"].to_numpy(),
            "fold": part["fold"].to_numpy(), "source": "leave-one-hotel-out",
        }, index=range(len(part)))
        tables = {}
        for kind, prefix, suffix in (("proba", "p_", "probabilities"), ("decision", "d_", "decision_function")):
            values = pd.DataFrame({t: part[f"{prefix}{t}"].to_numpy() for t in targets})
            table = pd.concat([base, values, meta], axis=1)
            table.to_csv(out / "decoding" / "video" / f"{scan.name}_desc-heldout_{suffix}.csv", index=False)
            tables[kind] = table
        figure = fig.plot_timeseries(
            tables["proba"], targets, tr, title=f"{title}  ·  video encoding (held-out hotels)  ·  {scan.name}",
            subtitle=f"{config['roi']} decoder  ·  {spec['name']}  ·  leave-one-hotel-out predictions",
        )
        fig.save(figure, out / "figures" / "video" / f"{scan.name}_desc-heldout_timeseries.png")


def run_decoding(subject, config, output_dir, tasks=None, classifiers=None, feature_mask_img=None,
                 zoom_group=None, overwrite=False):
    """Decode ``tasks`` with the classifiers fitted in ``output_dir`` (loaded when not given)."""
    t0 = time.time()
    subject = dec.normalize_subject(subject)
    spec = config["_experiment"]
    tasks = list(tasks or config.get("decode_tasks") or TASKS)
    unknown = [task for task in tasks if task not in TASKS]
    if unknown:
        raise ValueError(f"Unknown decoding tasks {unknown}; choose among {list(TASKS)}")
    output_dir = Path(output_dir)
    tag = dec.model_tag(config, subject, spec)
    if classifiers is None:
        classifiers = load_classifiers(output_dir, tag, trained_targets(output_dir, spec))
    if feature_mask_img is None:
        feature_path = feature_mask_path(output_dir, tag)
        if not feature_path.exists():
            raise FileNotFoundError(f"Missing {feature_path}: the decoder has to be trained first")
        feature_mask_img = nib.load(str(feature_path))
    dc = Decoding(subject, config, spec, output_dir, classifiers, feature_mask_img, zoom_group, t0, overwrite=overwrite)
    dc.log(f"=== Decoding sub-{subject} | {config['roi']} | {spec['name']} | tasks {tasks} | {dc.n_voxels} decoder voxels ===")
    dc.log("Writing one mask per task")
    write_used_masks(subject, config, output_dir)
    dec.save_run_config(dc.root / "decoding_config.json", {
        "decoder": "binary_one_vs_rest_decoding",
        "subject": subject,
        "roi": config["roi"],
        "experiment": spec,
        "model_tag": tag,
        "trained_output_dir": str(output_dir),
        "tasks": tasks,
        "categories": dc.targets,
        "n_decoder_voxels": dc.n_voxels,
        "hrf_delay_seconds": dc.delay,
        "fd_censoring": bool(config.get("fd_censoring", True)),
        "fd_threshold": float(config["fd_threshold"]) if config.get("fd_censoring", True) else None,
        "mask_template": config.get("mask_template", sc.DEFAULT_MASK_TEMPLATE),
        "overwrite": overwrite,
    })
    try:
        for task in tasks:
            dc.log(f"--- {task} ---")
            DECODERS[task](dc)
    finally:
        dc.write_status(tasks)
    dc.log(f"Done decoding sub-{subject} -> {dc.root}")
    return dc.root


def rest_volume_limit(config, subject):
    """TRs to keep for a rest that was acquired longer than the others (sub-06, sub-07)."""
    limits = config.get("rest_n_volumes") or {}
    subject = dec.normalize_subject(subject)
    value = limits.get(subject)
    return int(value) if value else None


def feature_mask_path(output_dir, tag):
    return Path(output_dir) / "maps" / f"{tag}_desc-decodervoxels_mask.nii.gz"


ONEVSREST_ROOT = Path("/home/users/m/milloz/bids_etude/derivatives/onevsrest_decoder")
REST_PROBABILITY_ORDER = ("landscape", "sport", "face", "room")


def result_roots(output_dir, config, subject):
    """The decoder folder, plus the same subject under onevsrest_decoder."""
    output_dir = Path(output_dir)
    roots = [output_dir]
    mirror = ONEVSREST_ROOT / config["roi"] / output_dir.parent.name / f"sub-{dec.normalize_subject(subject)}"
    if mirror.resolve() != output_dir.resolve():
        roots.append(mirror)
    return roots


def mask_filename(subject, roi, scan):
    role = scan.role or scan.acquisition or scan.task
    return f"sub-{dec.normalize_subject(subject)}_roi-{roi}_task-{scan.task}_desc-{role}_mask.nii.gz"


def save_mask_image(roots, subject, roi, scan, mask_img):
    """Write the mask actually used for this subject and task into every result folder."""
    name = mask_filename(subject, roi, scan)
    saved = []
    for root in roots:
        folder = Path(root) / "masks"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / name
        mask_img.to_filename(str(path))
        saved.append(path)
    return saved


def write_used_masks(subject, config, output_dir):
    """One binary mask per task (and per rest), for this subject and ROI.

    Video runs, the three rests, localiser, memoryT and memoryP each keep the union of
    their own bilateral ROIs. A mask that is not on its BOLD grid is not written.
    """
    subject = dec.normalize_subject(subject)
    roots = result_roots(output_dir, config, subject)
    scans = list(sc.video_scans(config, subject)) + list(sc.rest_scans(config, subject))
    for task in ("memoryT", "memoryP", "localiser"):
        scans.extend(sc.discover_scans(config, subject, task))
    rows = []
    for scan in scans:
        if scan.mask_error or not scan.bold_path.exists():
            print(f"  mask {scan.task} {scan.role}: not written ({scan.mask_error or 'BOLD missing'})", flush=True)
            continue
        try:
            bold = nib.load(str(scan.bold_path))
            mask = sc.load_roi_mask(scan, bold, save=True)
        except sc.ScanSkip as exc:
            print(f"  mask {scan.task} {scan.role}: not written ({exc})", flush=True)
            continue
        paths = save_mask_image(roots, subject, config["roi"], scan, mask)
        n_voxels = int((np.asarray(mask.dataobj) > 0).sum())
        rows.append({
            "subject": f"sub-{subject}", "roi": config["roi"], "task": scan.task, "role": scan.role,
            "acquisition": scan.acquisition, "scan": scan.name, "n_voxels": n_voxels,
            "mask": paths[0].name,
        })
        print(f"  mask {scan.task} {scan.role}: {n_voxels} voxels -> {paths[0].name}", flush=True)
    if rows:
        table = pd.DataFrame(rows)
        for root in roots:
            folder = Path(root) / "masks"
            folder.mkdir(parents=True, exist_ok=True)
            table.to_csv(folder / f"sub-{subject}_roi-{config['roi']}_masks_used.csv", index=False)
    return rows


def write_resting_probabilities(output_dir, config, subject, scan, table):
    """``resting/pre_probabilities.csv`` (and post, post_second), as in onevsrest_decoder."""
    columns = ["TR", "time"] + [name for name in REST_PROBABILITY_ORDER if name in table.columns]
    slim = table.loc[:, columns]
    name = f"{scan.role}_probabilities.csv"
    for root in result_roots(output_dir, config, subject):
        folder = Path(root) / "resting"
        folder.mkdir(parents=True, exist_ok=True)
        slim.to_csv(folder / name, index=False)
