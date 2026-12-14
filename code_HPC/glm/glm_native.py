#!/usr/bin/env python
"""
Inputs
    Video BOLD comes from ``fmri_to_video1/outputs/sub-*`` (``video1_func_root``).
    The runs are ``runs_video`` for that subject, unless ``runs_video_override``
    names them (sub-24: run 01, and run 03 plus run 04, the split second run).
    Every file is in the first run's task-video space:
        ausub-<sub>_ses-<ses>_task-video_run-<first>_bold.nii.gz          1st run, reference space
        sub-<sub>_ses-<ses>_task-video_run-<run>_on_video1.nii.gz         later run, registered there
        sub-<sub>_ses-<ses>_task-video_run-<run>_bold_on_video1.nii.gz    same, when the file keeps ``_bold``
    Motion is the SPM realignment file of that same BIDS run, next to the video1 outputs:
        <video1_func_root>/sub-XX/ses-YY/func/rp_<scan>_bold.txt
    Events stay the BIDS events of that run:
        <dataset_root>/sub-XX/ses-YY/func/<scan>_events.tsv
    Localiser BOLD is still the SPM native preproc (``help.py``).

Mask
    ``roi_masks`` in the config names the video1 mask for each ROI.
    Cortex (``--roi brain``): ``masks/sub-XX_meanvideo1_mask.nii.gz``.
    Hippocampus (``--roi hippocampal``): ``masks/s4_sub-XX_MTL_mask_bin.nii.gz``.
    Without ``roi_masks``, brain stays the nilearn EPI mask and hippocampus stays
    ``masks/sub-XX_hp_mask.nii.gz``.
    One nilearn ``FirstLevelModel`` is fit on the runs together.

Outputs: <output_root>/sub-XX/task-<task>[_roi-hippocampal]/{design_matrices,maps,mask,run_config.json}
    maps/sub-XX_task-<task>_contrast-<name>_{effect,t,z}_map.nii.gz   (native space)
Nothing finished is overwritten unless --overwrite is given. The hippocampal run has its
own folder, so a finished whole-brain GLM does not count as the hippocampal GLM.
"""
from __future__ import annotations
import os
os.environ.setdefault("MPLBACKEND", "Agg")
from nilearn.glm.first_level import make_first_level_design_matrix
import argparse
import dataclasses
import json
from datetime import datetime
from pathlib import Path
from nilearn.glm.first_level import FirstLevelModel
from nilearn.plotting import plot_design_matrix
import nibabel as nib
import numpy as np
import pandas as pd
import help as hp

HERE = Path(__file__).resolve().parent

MOTION_NAMES = ["trans_x", "trans_y", "trans_z", "rot_x", "rot_y", "rot_z"]
VIDEO_CATEGORIES = ("map", "landscape", "sport", "room", "face")
MEMORY_SUFFIX = {"L": "mem_landscape", "R": "mem_room", "S": "mem_sport", "F": "mem_face"}
OUTPUT_KEYS = {"effect_size": "effect", "stat": "t", "z_score": "z"}


# ----------------------------------------------------------------------------- config
def load_config(path):
    """GLM config on top of the decoder config (paths, runs_video, masks...)."""
    path = Path(path).resolve()
    with open(path) as handle:
        glm_config = json.load(handle)
    base_path = (path.parent / glm_config.get("base_config", "../linear_decoder/config.json")).resolve()
    with open(base_path) as handle:
        config = json.load(handle)
    config.update(glm_config)
    # help.make_scan builds a mask path for every scan. The whole-brain GLM never reads it;
    # the hippocampal GLM replaces this with rois.hippocampal (HPC-whole, amygdala).
    config.setdefault("roi", "cortical")
    config.setdefault("analysis_roi", "brain")
    config["_config_path"] = str(path)
    config["_base_config_path"] = str(base_path)
    return config


def canonical_analysis_roi(roi):
    """``brain`` (whole brain) or ``hippocampal`` (HPC-whole and amygdala)."""
    key = str(roi).strip().lower().replace("-", "_")
    if key in ("brain", "whole", "whole_brain", ""):
        return "brain"
    if key in ("hippocampal", "hippocampus", "hip", "hp"):
        return "hippocampal"
    raise ValueError(f"roi must be 'brain' or 'hippocampal', got {roi!r}")


def select_roi(config, roi):
    """Copy of ``config`` for this analysis.

    ``hippocampal`` turns on the ROI block (mask label HP, native ROIs HPC-whole and
    amygdala) so ``help`` resolves ``derivatives/masks_nat-fmri``.
    """
    name = canonical_analysis_roi(roi)
    if name == "brain":
        selected = dict(config)
        selected["analysis_roi"] = "brain"
        selected.setdefault("roi", "cortical")
        return selected
    selected = hp.apply_roi_config(config, name)
    selected["analysis_roi"] = name
    return selected


# ---------------------------------------------------------------------------- events
def events_video(events_path):
    """Video task: block categories, rest -> no_task, question periods (qe, mem_*)."""
    events = pd.read_csv(events_path, sep="\t")
    rows = []
    for _, row in events.iterrows():
        trial_type = str(row["trial_type"])
        if trial_type.startswith("emotional_qst"):
            name = "qe"
        elif trial_type.startswith("memory_qst"):
            name = MEMORY_SUFFIX.get(trial_type[-1])
            if name is None:
                continue
        elif trial_type == "rest":
            name = "no_task"
        elif trial_type in VIDEO_CATEGORIES:
            name = trial_type
        else:
            continue
        rows.append({"onset": float(row["onset"]), "duration": float(row["duration"]), "trial_type": name})
    return pd.DataFrame(rows, columns=["onset", "duration", "trial_type"])


def events_localiser(events_path):
    """Localiser: one regressor per image category (image_display events)."""
    events = pd.read_csv(events_path, sep="\t")
    keep = events[(events["trial_type"].astype(str) == "image_display")
                  & events["category"].isin(["landscape", "sport", "room", "face"])]
    return pd.DataFrame({
        "onset": keep["onset"].astype(float),
        "duration": keep["duration"].astype(float),
        "trial_type": keep["category"].astype(str),
    }).reset_index(drop=True)


EVENT_READERS = {"video": events_video, "localiser": events_localiser}


# ------------------------------------------------------------------------ design matrix
def frame_times_for(n_volumes, tr):
    """Time of each volume. SPM refslice=0, so volume i is at i*TR, not i*TR + TR/2."""
    return np.arange(int(n_volumes), dtype=float) * float(tr)


def confounds_for(data, fd_threshold):
    """6 SPM motion parameters + one spike regressor per volume with FD > threshold."""
    table = pd.DataFrame(data.motion, columns=MOTION_NAMES)
    n_spikes = 0
    if fd_threshold is not None:
        spikes = np.flatnonzero(np.asarray(data.fd) > float(fd_threshold))
        for number, index in enumerate(spikes):
            column = np.zeros(len(table))
            column[index] = 1.0
            table[f"spike_reg_{number:02d}"] = column
        n_spikes = int(len(spikes))
    return table, n_spikes


def build_design_matrix(data, events, tr, task_config, fd_threshold, extra_regs=None):
    """Design matrix; ``extra_regs`` (DataFrame, one row per volume, e.g. cardiac RETROICOR) is appended."""
    

    confounds, n_spikes = confounds_for(data, fd_threshold)
    if extra_regs is not None:
        if len(extra_regs) != len(confounds):
            raise ValueError(f"{len(extra_regs)} extra regressor rows for {len(confounds)} volumes")
        confounds = pd.concat([confounds, extra_regs.reset_index(drop=True)], axis=1)
    matrix = make_first_level_design_matrix(
        frame_times_for(data.n_volumes, tr),
        events,
        hrf_model=task_config.get("hrf_model", "spm"),
        drift_model=task_config.get("drift_model", "cosine"),
        high_pass=task_config.get("high_pass", 0.01),
        drift_order=task_config.get("drift_order", 1),
        add_regs=confounds,
    )
    order = [name for name in task_config["order"] if name in matrix.columns]
    others = [name for name in matrix.columns if name not in order]
    return matrix[order + others], n_spikes


def contrast_vectors(weights, matrices):
    """One vector per run from {regressor: weight}; None if a run lacks one of the regressors."""
    vectors = []
    for matrix in matrices:
        missing = [name for name in weights if name not in matrix.columns]
        if missing:
            return None, missing
        vector = np.zeros(matrix.shape[1])
        for name, weight in weights.items():
            vector[list(matrix.columns).index(name)] = weight
        vectors.append(vector)
    return vectors, []


# ------------------------------------------------------------------------------ scans
def _bids_stem(bold_path):
    """``sub-06_ses-01_task-video_run-01`` from an ausub or registered video1 file."""
    name = Path(bold_path).name
    if name.startswith("ausub-"):
        stem = name.replace(".nii.gz", "")
        if stem.endswith("_bold"):
            stem = stem[: -len("_bold")]
        return "sub-" + stem[len("ausub-"):]
    for suffix in ("_bold_on_video1.nii.gz", "_on_video1.nii.gz"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return name.replace(".nii.gz", "")


def _session_run(bold_path):
    parts = _bids_stem(bold_path).split("_")
    session = parts[1].removeprefix("ses-")
    run = next((part.removeprefix("run-") for part in parts if part.startswith("run-")), None)
    return session, run


def _one_bold(folder, pattern, subject, what):
    found = sorted(
        path for path in folder.glob(pattern)
        if path.is_file() and not path.name.startswith(".")
    )
    if len(found) == 1:
        return found[0]
    present = sorted(
        path.name for path in folder.glob("*task-video*")
        if path.is_file() and not path.name.startswith(".")
    )
    listed = ", ".join(present) or "none"
    raise hp.ScanSkip(
        f"sub-{subject}: {what} ({pattern}) matched {len(found)} files in {folder}; "
        f"video files there: {listed}"
    )


def _registered_bold(folder, subject, session, run, reference_run):
    """A run registered into the first video run. ``_bold_on_video1`` is the same file."""
    names = [
        f"sub-{subject}_ses-{session}_task-video_run-{run}_on_video1.nii.gz",
        f"sub-{subject}_ses-{session}_task-video_run-{run}_bold_on_video1.nii.gz",
    ]
    found = [folder / name for name in names if (folder / name).is_file()]
    if len(found) == 1:
        return found[0]
    present = sorted(
        path.name for path in folder.glob("*task-video*")
        if path.is_file() and not path.name.startswith(".")
    )
    listed = ", ".join(present) or "none"
    raise hp.ScanSkip(
        f"sub-{subject}: run {run} registered to run {reference_run} matched {len(found)} of {names}; "
        f"video files there: {listed}"
    )


def video_runs_for(config, subject):
    """Run numbers for the GLM. ``runs_video_override`` replaces ``runs_video`` for that subject."""
    override = config.get("runs_video_override") or {}
    if subject in override:
        return [str(run) for run in override[subject]]
    return [str(run) for run in config.get("runs_video", {}).get(subject, [])]


def explicit_mask_path(config, subject):
    """Video1 mask for this ROI, or None when the brain fit should use an EPI mask."""
    roi = canonical_analysis_roi(config.get("analysis_roi", "brain"))
    templates = config.get("roi_masks") or {}
    pattern = templates.get(roi)
    if pattern is None and roi == "hippocampal" and not templates:
        pattern = "sub-{subject}_hp_mask.nii.gz"
    if not pattern:
        return None
    return Path(config["video1_masks_dir"]) / str(pattern).format(subject=subject)


def video_scans_video1(config, subject):
    """The configured video runs, all in the first run's task-video space.

    The first run is the ausub file (the reference space). Each later run is
    ``sub-*_task-video_run-<run>_on_video1.nii.gz`` or ``*_bold_on_video1.nii.gz``.
    Sub-24 lists three runs: 01, then 03 and 04 (the split second run).
    A configured ROI mask is applied to every run. They share the video1 grid.
    """
    subject = hp.normalize_subject(subject)
    runs = video_runs_for(config, subject)
    if len(runs) < 2:
        raise hp.ScanSkip(f"sub-{subject}: video GLM needs at least two runs, got {runs or 'none'}")
    session = str(config.get("session", "01"))
    folder = Path(config["video1_func_root"]) / f"sub-{subject}"
    if not folder.is_dir():
        raise hp.ScanSkip(f"no fmri_to_video1 outputs for sub-{subject} ({folder})")
    first = runs[0]
    paths = [
        _one_bold(
            folder, f"ausub-{subject}_ses-{session}_task-video_run-{first}_bold.nii.gz",
            subject, f"1st video run {first} (ausub reference)",
        )
    ]
    for run in runs[1:]:
        paths.append(_registered_bold(folder, subject, session, run, first))
    scans = []
    for path in paths:
        run_session, run = _session_run(path)
        base = hp.make_scan(
            config, subject, run_session, config.get("task", "video"), run, role=f"video_run-{run}",
        )
        stem = _bids_stem(path)
        fields = {
            "bold_path": path,
            "motion_path": folder / f"ses-{run_session}" / "func" / f"rp_{stem}_bold.txt",
        }
        mask_path = explicit_mask_path(config, subject)
        if mask_path is not None:
            fields.update({
                "mask_path": mask_path,
                "mask_sources": (),
                "mask_error": "",
                "acquisition": "video1",
            })
        scans.append(dataclasses.replace(base, **fields))
    return scans


def scans_for(config, subject, task):
    if task == "video":
        return video_scans_video1(config, subject)
    return hp.discover_scans(config, subject, task)


def load_run(scan, task, tr, need_mask=False):
    data = hp.load_scan(scan, need_events=True, need_mask=need_mask)
    header_tr = float(data.img.header.get_zooms()[3])
    if abs(header_tr - tr) > 1e-3:
        raise hp.ScanSkip(f"{scan.bold_path.name}: TR in the header is {header_tr}, config says {tr}")
    return data, EVENT_READERS[task](scan.events_path)


def check_same_grid(runs):
    first = runs[0][0]
    for data, _ in runs[1:]:
        if not hp.same_grid(first.img, data.img):
            raise hp.GridMismatch(f"{data.scan.bold_path.name} is not on the grid of {first.scan.bold_path.name}")


# ------------------------------------------------------------------------------- main
def output_dir_for(config, subject, task, physio=False, physio_tapas=False, roi="brain"):
    """Physio results go to a separate root so the plain GLM is kept.

    ``--physio`` writes ``<output_root>_cardiac`` (Python RETROICOR).
    ``--physio-tapas`` writes ``<output_root>_tapas`` (TAPAS PhysIO regressors).
    A hippocampal GLM is ``task-<task>_roi-hippocampal``, next to the whole-brain folder.
    """
    root = hp.resolve_path(config["output_root"])
    if physio_tapas:
        root = root.with_name(root.name + config.get("physio_tapas", {}).get("output_suffix", "_tapas"))
    elif physio:
        root = root.with_name(root.name + config.get("physio", {}).get("output_suffix", "_cardiac"))
    task_dir = f"task-{task}" if roi == "brain" else f"task-{task}_roi-{roi}"
    return root / f"sub-{subject}" / task_dir


def load_tapas_regressors(config, scan, n_volumes):
    """Cardiac RETROICOR columns written by TAPAS PhysIO (``multiple_regressors.txt``).

    PhysIO's Fourier expansion is cos(m*phase), sin(m*phase) for m = 1..order
    (order 3 -> 6 columns).
    """
    root = Path(config.get("physio_tapas", {}).get(
        "output_dir", "/home/users/m/milloz/bids_etude/derivatives/physio_tapas"))
    path = root / f"sub-{scan.subject}" / scan.name / "multiple_regressors.txt"
    if not path.exists():
        raise FileNotFoundError(f"TAPAS regressors not found: {path}")
    table = pd.read_csv(path, sep=r"\s+", header=None, engine="python")
    if len(table) != int(n_volumes):
        raise ValueError(f"{path.name}: {len(table)} rows for {n_volumes} volumes")
    n_cols = int(table.shape[1])
    if n_cols < 2 or n_cols % 2:
        raise ValueError(f"{path.name}: expected pairs of cos/sin columns, got {n_cols}")
    names = []
    for order in range(1, n_cols // 2 + 1):
        names.extend([f"card_cos{order}", f"card_sin{order}"])
    table.columns = names
    return table, {"source": "tapas_physio", "file": str(path), "n_regressors": n_cols, "flag": "ok"}


def run_subject(config, subject, task, overwrite=False, physio=False, physio_tapas=False, roi="brain"):
    

    subject = hp.normalize_subject(subject)
    if task not in config["tasks"]:
        raise KeyError(f"unknown task {task}; choose from {list(config['tasks'])}")
    task_config = config["tasks"][task]
    fd_threshold = config.get("fd_threshold", 0.5)
    smoothing_fwhm = config.get("smoothing_fwhm", 4.0)
    tr = float(config["tr"])

    if physio and physio_tapas:
        raise ValueError("choose either the Python physio regressors or the TAPAS ones")
    analysis_roi = canonical_analysis_roi(config.get("analysis_roi", roi or "brain"))
    out_dir = output_dir_for(config, subject, task, physio, physio_tapas, analysis_roi)
    status_path = out_dir / "run_config.json"
    if status_path.exists() and not overwrite:
        with open(status_path) as handle:
            if json.load(handle).get("status") == "complete":
                print(f"sub-{subject} {task}: already complete in {out_dir} (use --overwrite to redo)")
                return out_dir

    scans = scans_for(config, subject, task)
    if not scans:
        raise hp.ScanSkip(f"no preprocessed {task} scan found for sub-{subject}")
    runs = []
    for scan in scans:
        print(f"loading {scan.name} <- {scan.bold_path}")
        runs.append(load_run(scan, task, tr, need_mask=explicit_mask_path(config, subject) is not None))
    check_same_grid(runs)

    matrices, n_spikes, design_info = [], [], []
    (out_dir / "design_matrices").mkdir(parents=True, exist_ok=True)
    for data, events in runs:
        extra, physio_qc = None, None
        if physio_tapas:  # TAPAS PhysIO; a missing file stops the subject (no mixed models)
            extra, physio_qc = load_tapas_regressors(config, data.scan, data.n_volumes)
            print(f"{data.scan.name}: TAPAS regressors ({extra.shape[1]}) from {physio_qc['file']}")
        elif physio:  # Python cardiac RETROICOR; a missing recording stops the subject
            import physio as physio_module
            physio_cfg = config.get("physio", {})
            extra, physio_qc = physio_module.process_scan(
                config, data.scan, data.n_volumes, physio_cfg.get("cardiac_order", 3),
                physio_module.physio_dir(config) / f"sub-{subject}")
            print(f"{data.scan.name}: cardiac regressors ({extra.shape[1]}), {physio_qc['flag']}")
        matrix, spikes = build_design_matrix(data, events, tr, task_config, fd_threshold, extra_regs=extra)
        matrices.append(matrix)
        n_spikes.append(spikes)
        stem = out_dir / "design_matrices" / f"{data.scan.name}_design"
        matrix.to_csv(f"{stem}.csv", index=False)
        plot_design_matrix(matrix, output_file=f"{stem}.png")
        design_info.append({
            "scan": data.scan.name, "bold": str(data.scan.bold_path),
            "motion": str(data.scan.motion_path),
            "n_volumes": data.n_volumes, "n_events": int(len(events)),
            "n_spike_regressors": spikes, "regressors": [c for c in matrix.columns if c in task_config["order"]],
            "n_cardiac_regressors": 0 if extra is None else int(extra.shape[1]),
            "physio_qc": physio_qc,
        })

    maps_dir = out_dir / "maps"
    maps_dir.mkdir(exist_ok=True)
    (out_dir / "mask").mkdir(exist_ok=True)
    contrast_log = []
    n_jobs = int(config.get("n_jobs", 1))
    # One mask for every run (they share the video1 grid).
    # Copy the BOLD affine so a 1e-6 difference does not make nilearn resample.
    mask_img = None
    if explicit_mask_path(config, subject) is not None:
        loaded = hp.load_roi_mask(runs[0][0].scan, runs[0][0].img, save=False)
        mask_img = nib.Nifti1Image(
            (np.asarray(loaded.dataobj) > 0).astype(np.uint8), runs[0][0].img.affine)
    model = FirstLevelModel(
        t_r=tr, slice_time_ref=0.0, mask_img=mask_img,
        smoothing_fwhm=smoothing_fwhm, n_jobs=n_jobs, minimize_memory=True)
    model.fit([data.img for data, _ in runs], design_matrices=matrices)
    label = "brain" if analysis_roi == "brain" else "HP"
    plot_mask = out_dir / "mask" / f"sub-{subject}_task-{task}_desc-{label}_mask.nii.gz"
    nib.save(model.masker_.mask_img_, str(plot_mask))
    n_mask = int(np.asarray(model.masker_.mask_img_.dataobj).sum())
    mask_log = {"plot_mask": str(plot_mask), "n_voxels": n_mask}
    
    
    if mask_img is not None:
        mask_log["file"] = str(runs[0][0].scan.mask_path)
    print(f"{label} mask: {n_mask} voxels ({plot_mask})")
    for name, weights in task_config["contrasts"].items():
        vectors, missing = contrast_vectors(weights, matrices)
        if vectors is None:
            print(f"skip contrast {name}: regressor(s) {missing} absent from at least one run")
            contrast_log.append({"contrast": name, "status": "skipped", "missing": missing})
            continue
        results = model.compute_contrast(vectors, stat_type="t", output_type="all")
        for key, prefix in OUTPUT_KEYS.items():
            results[key].to_filename(
                str(maps_dir / f"sub-{subject}_task-{task}_contrast-{name}_{prefix}_map.nii.gz"))
        contrast_log.append({"contrast": name, "status": "done", "weights": weights})
    space = "video1" if task == "video" else "native"
    space = f"{space}, {label}"

    summary = {
        "status": "complete",
        "finished": datetime.now().isoformat(timespec="seconds"),
        "subject": subject, "task": task, "roi": analysis_roi, "space": space,
        "frame_times": "arange(n_volumes) * TR, starting at 0 (SPM refslice=0, no TR/2)",
        "tr": tr,
        "smoothing_fwhm": smoothing_fwhm,
        "hrf_model": task_config.get("hrf_model", "spm"),
        "drift_model": task_config.get("drift_model", "cosine"),
        "high_pass": task_config.get("high_pass", 0.01),
        "motion": "SPM rp_*.txt (6 parameters)",
        "spike_regressors": True, "fd_threshold": fd_threshold,
        "cardiac_retroicor": bool(physio or physio_tapas),
        "physio_source": "tapas" if physio_tapas else ("python" if physio else None),
        "mask_voxels": n_mask,
        "plot_mask": None if mask_log is None else mask_log.get("plot_mask"),
        "mask": mask_log,
        "scans": design_info, "contrasts": contrast_log,
        "config": config["_config_path"],
    }
    with open(status_path, "w") as handle:
        json.dump(summary, handle, indent=2)
    print(f"sub-{subject} {task}: maps in {maps_dir}")
    if summary.get("plot_mask"):
        print(f"sub-{subject} {task}: plot with {summary['plot_mask']}")
    return out_dir


def main():
    parser = argparse.ArgumentParser(description="First-level GLM on SPM12-preprocessed native-space scans")
    parser.add_argument("--config", default=str(HERE / "config_glm_native.json"))
    parser.add_argument("--subject", required=True)
    parser.add_argument("--task", default="video", help="video or localiser")
    parser.add_argument("--roi", default="brain",
                        help="brain (whole brain) or hippocampal (masks/sub-*_hp_mask.nii.gz)")
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--physio", action="store_true",
                        help="add cardiac RETROICOR regressors from physio.py "
                             "(needs a pulse recording for every run); "
                             "results go to <output_root>_cardiac")
    parser.add_argument("--physio-tapas", action="store_true",
                        help="add TAPAS PhysIO cardiac RETROICOR regressors "
                             "(multiple_regressors.txt for every run); "
                             "results go to <output_root>_tapas")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    config = select_roi(load_config(args.config), args.roi)
    if args.output_root:
        config["output_root"] = args.output_root
    run_subject(config, args.subject, args.task, overwrite=args.overwrite,
                physio=args.physio, physio_tapas=args.physio_tapas)


if __name__ == "__main__":
    main()
