#!/usr/bin/env python
"""Access to the SPM-preprocessed scans, their motion, events and their own ROI masks.

Layout (everything in native space, see ``config.json``):

    <preproc_root>/sub-XX/ses-YY/func/au<scan>_bold.nii.gz   preprocessed BOLD
    <preproc_root>/sub-XX/ses-YY/func/rp_<scan>_bold.txt     realignment parameters
    <dataset_root>/sub-XX/ses-YY/func/<scan>_events.tsv      raw BIDS events
    <masks_dir>/<roi>/sub-XX/<acquisition>/*LR.nii.gz        bilateral ROI, one per BOLD

``<scan>`` is e.g. ``sub-11_ses-01_task-video_run-02`` (``run`` is absent for scans
such as the memoryT / localiser / session-2 rest).

``<acquisition>`` is the mask folder for that BOLD: ``video1`` / ``video2`` in the order
of ``runs_video``, ``rest1`` / ``rest2`` / ``rest3`` in the order pre / post / post_second,
and ``localiser`` / ``memoryP`` / ``memoryT`` for those tasks.

Each decoder builds its own mask by a voxel-wise OR of its bilateral ROIs (HP: HPC-whole
and amygdala; Cortex: the cortical list in ``config.json``). The training feature mask is
the voxels shared by the video-run masks, so both training runs use the same columns.
Decoding another BOLD rebuilds that BOLD's own union and reads it on the training columns;
voxels outside its union are filled with the training mean. A missing ROI file stops that
scan. A scan whose grid is not the training grid is moved onto it with the NIfTI affine,
together with its own mask.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

import decoder as dec

FD_RADIUS_MM = 50.0
DEFAULT_MASK_TEMPLATE = "{masks_dir}/sub-{subject}/{scan}_desc-{mask_label}_mask.nii.gz"
TASK_ACQUISITIONS = {"localiser": "localiser", "memoryP": "memoryP", "memoryT": "memoryT"}


class ScanSkip(Exception):
    """A scan that cannot be used; the message is the reason that gets reported."""

class GridMismatch(ScanSkip):
    pass

@dataclass(frozen=True)
class Scan:
    subject: str
    session: str
    task: str
    run: str | None
    role: str
    name: str
    bold_path: Path
    motion_path: Path
    events_path: Path
    mask_path: Path
    acquisition: str = ""
    mask_sources: tuple = ()
    mask_error: str = ""

    @property
    def label(self):
        return self.name


def scan_name(subject, session, task, run=None):
    name = f"sub-{subject}_ses-{session}_task-{task}"
    return name if run in (None, "") else f"{name}_run-{run}"


def _first_existing(paths):
    for path in paths:
        if path.exists():
            return path
    return paths[0]


def make_scan(config, subject, session, task, run, role):
    """Build the paths of one scan. The ``run`` entity is dropped when no file carries it."""
    subject = dec.normalize_subject(subject)
    session = str(session)
    run = None if run in (None, "") else str(run)
    prefix = config.get("preproc_prefix", "au")
    func = dec.resolve_path(config["preproc_root"]) / f"sub-{subject}" / f"ses-{session}" / "func"
    file_run = run
    if run is not None and not (func / f"{prefix}{scan_name(subject, session, task, run)}_bold.nii.gz").exists():
        if (func / f"{prefix}{scan_name(subject, session, task, None)}_bold.nii.gz").exists():
            file_run = None
    # Keep the configured run in the scan name when the file itself has none,
    # so two runs that share one BOLD (sub-06 ses-02 rest2 and rest3) stay distinct.
    name = scan_name(subject, session, task, run)
    file_stem = scan_name(subject, session, task, file_run)
    raw_func = dec.resolve_path(config["dataset_root"]) / f"sub-{subject}" / f"ses-{session}" / "func"
    events_path = _first_existing([
        raw_func / f"{name}_events.tsv",
        raw_func / f"{file_stem}_events.tsv",
        raw_func / f"{scan_name(subject, session, task, None)}_events.tsv",
    ])
    acquisition, sources, mask_error, mask_path = resolve_mask(config, subject, session, task, run, name)
    return Scan(
        subject=subject,
        session=session,
        task=task,
        run=run,
        role=role,
        name=name,
        bold_path=func / f"{prefix}{file_stem}_bold.nii.gz",
        motion_path=func / f"rp_{file_stem}_bold.txt",
        events_path=events_path,
        mask_path=mask_path,
        acquisition=acquisition,
        mask_sources=sources,
        mask_error=mask_error)


def mask_path_for(config, subject, session, task, run, name):
    template = config.get("mask_template", DEFAULT_MASK_TEMPLATE)
    return Path(template.format(
        masks_dir=str(dec.resolve_path(config["masks_dir"])),
        subject=subject,
        session=session,
        task=task,
        run="" if run is None else run,
        scan=name,
        roi=config.get("roi", ""),
        mask_label=config.get("mask_label", config.get("roi", "")),
        acquisition="",
    ))


def masks_root(config):
    return dec.resolve_path(config["masks_dir"])

def acquisition_name(config, subject, session, task, run, name):
    """Mask-folder name for one BOLD (video1, rest2, localiser, ...)."""
    subject = dec.normalize_subject(subject)
    run_key = "" if run is None else str(run)
    if task == config.get("task", "video"):
        if subject not in config.get("runs_video", {}):
            raise ScanSkip(f"{name}: sub-{subject} is not in runs_video, so it has no video mask")
        runs = [str(item) for item in config["runs_video"][subject]]
        if run_key not in runs:
            raise ScanSkip(
                f"{name}: video run {run_key or 'none'} is not one of the training runs "
                f"({', '.join(runs)}); masks are video1..video{len(runs)} in that order"
            )
        return f"video{runs.index(run_key) + 1}"
    if task == config.get("rest_task", "rest"):
        if subject not in config.get("runs_resting_state", {}):
            raise ScanSkip(f"{name}: sub-{subject} has no resting-state runs, so it has no rest mask")
        runs = [str(item) for item in config["runs_resting_state"][subject]]
        sessions = dec.rest_sessions_for_subject(config, subject)
        matches = [
            index for index, (ses, item) in enumerate(zip(sessions, runs))
            if str(ses) == str(session) and (run_key == "" or run_key == str(item))
        ]
        if len(matches) != 1:
            raise ScanSkip(
                f"{name}: cannot match one rest mask for session {session} run {run_key or 'none'} "
                f"(matched positions {matches or 'none'}; masks are rest1, rest2, rest3)"
            )
        return f"rest{matches[0] + 1}"
    if task in TASK_ACQUISITIONS:
        return TASK_ACQUISITIONS[task]
    raise ScanSkip(f"{name}: no native ROI masks are defined for task {task}")


def combined_mask_path(config, subject, acquisition):
    label = config.get("mask_label", config.get("roi", "roi"))
    directory = masks_root(config) / "combined" / f"sub-{subject}" / acquisition
    return directory / f"sub-{subject}_acq-{acquisition}_desc-{label}_mask.nii.gz"


def resolve_mask(config, subject, session, task, run, name):
    """Bilateral ``*LR.nii.gz`` files for this scan, and where their union is saved.

    A missing folder or a folder without exactly one bilateral mask is recorded on the
    scan (``mask_error``) instead of being skipped quietly.
    """
    subject = dec.normalize_subject(subject)
    folders = list(config.get("native_rois") or [])
    if not folders:
        return "", (), "", mask_path_for(config, subject, session, task, run, name)
    try:
        acquisition = acquisition_name(config, subject, session, task, run, name)
    except ScanSkip as exc:
        return "", (), str(exc), masks_root(config) / "combined" / f"sub-{subject}" / "missing"
    missing = []
    paths = []
    root = masks_root(config)
    for folder in folders:
        directory = root / folder / f"sub-{subject}" / acquisition
        found = sorted(directory.glob("*LR.nii.gz")) if directory.is_dir() else []
        if len(found) != 1:
            missing.append(f"{folder}/{acquisition} ({len(found)} *LR.nii.gz in {directory})")
        else:
            paths.append(found[0])
    error = ""
    if missing:
        error = "missing bilateral ROI mask: " + "; ".join(missing)
    return acquisition, tuple(paths), error, combined_mask_path(config, subject, acquisition)


def video_scans(config, subject):
    subject = dec.normalize_subject(subject)
    if subject not in config["runs_video"]:
        raise KeyError(f"sub-{subject} is not in runs_video")
    return [make_scan(config, subject, config["session"], config["task"], run, role=f"video_run-{run}") for run in config["runs_video"][subject]]

def rest_scans(config, subject):
    """pre / post / post_second rest scans (config: runs_resting_state, rest_sessions, rest_names)."""
    subject = dec.normalize_subject(subject)
    if subject not in config.get("runs_resting_state", {}):
        return []
    runs = list(config["runs_resting_state"][subject])
    sessions = dec.rest_sessions_for_subject(config, subject)
    names = list(config.get("rest_names", ["pre", "post", "post_second"]))
    if not (len(runs) == len(sessions) == len(names)):
        raise ValueError("runs_resting_state, rest_sessions and rest_names must have the same length")
    task = config.get("rest_task", "rest")
    return [make_scan(config, subject, session, task, run, role=name) for name, session, run in zip(names, sessions, runs)]

def discover_scans(config, subject, task):
    """Every preprocessed scan of ``task`` found on disk for this subject (any session / run)."""
    subject = dec.normalize_subject(subject)
    prefix = config.get("preproc_prefix", "au")
    root = dec.resolve_path(config["preproc_root"]) / f"sub-{subject}"
    pattern = re.compile(rf"^{re.escape(prefix)}sub-{re.escape(subject)}_ses-(?P<ses>[^_]+)_task-{re.escape(task)}(?:_run-(?P<run>[^_]+))?_bold\.nii(?:\.gz)?$")
    found = []
    for path in sorted(root.glob(f"ses-*/func/{prefix}sub-{subject}_ses-*_task-{task}*_bold.nii*")):
        match = pattern.match(path.name)
        if match:
            found.append((match.group("ses"), match.group("run")))
    scans = []
    for session, run in sorted(set(found), key=lambda item: (item[0], item[1] or "")):
        role = f"ses-{session}" + (f"_run-{run}" if run else "")
        scans.append(make_scan(config, subject, session, task, run, role=role))
    return scans


def scan_flags(scan):
    sources_ok = bool(scan.mask_sources) and all(path.exists() for path in scan.mask_sources) and not scan.mask_error
    legacy_ok = not scan.mask_sources and not scan.mask_error and scan.mask_path.exists()
    return {
        "bold_found": scan.bold_path.exists(),
        "motion_found": scan.motion_path.exists(),
        "events_found": scan.events_path.exists(),
        "mask_found": sources_ok or legacy_ok,
    }


def scan_problems(scan, need_events=False, need_mask=True):
    flags = scan_flags(scan)
    problems = []
    if not flags["bold_found"]:
        problems.append(f"preprocessed BOLD not found ({scan.bold_path.name})")
    if not flags["motion_found"]:
        problems.append(f"motion file not found ({scan.motion_path.name})")
    if need_events and not flags["events_found"]:
        problems.append(f"events not found ({scan.events_path.name})")
    if need_mask and scan.mask_error:
        problems.append(scan.mask_error)
    elif need_mask and not flags["mask_found"]:
        problems.append(f"mask not found ({scan.mask_path.name})")
    return problems


def load_motion(path):
    """SPM realignment parameters: 3 translations (mm) then 3 rotations (rad)."""
    motion = np.loadtxt(path, ndmin=2)
    if motion.shape[1] != 6:
        raise ScanSkip(f"{Path(path).name} has {motion.shape[1]} columns, expected 6")
    return motion


def framewise_displacement(motion, radius=FD_RADIUS_MM):
    """Power et al. FD from the realignment parameters (rotations projected on a 50 mm sphere)."""
    delta = np.abs(np.diff(motion, axis=0, prepend=motion[:1]))
    return delta[:, :3].sum(axis=1) + radius * delta[:, 3:].sum(axis=1)


@dataclass
class ScanData:
    scan: Scan
    img: object
    motion: np.ndarray
    fd: np.ndarray

    @property
    def n_volumes(self):
        return int(self.img.shape[-1])

    def cropped(self, n_volumes):
        n_volumes = int(n_volumes)
        if n_volumes >= self.n_volumes:
            return self
        return ScanData(self.scan, self.img.slicer[..., :n_volumes], self.motion[:n_volumes], self.fd[:n_volumes])


def load_scan(scan, need_events=False, need_mask=True):
    """Open the BOLD (lazily) and its motion; raise ScanSkip when something is missing."""
    problems = scan_problems(scan, need_events=need_events, need_mask=need_mask)
    if problems:
        raise ScanSkip("; ".join(problems))
    img = nib.load(str(scan.bold_path))
    if len(img.shape) != 4:
        raise ScanSkip(f"{scan.bold_path.name} is not a 4D image")
    motion = load_motion(scan.motion_path)
    if len(motion) != img.shape[-1]:
        raise ScanSkip(f"motion has {len(motion)} rows but BOLD has {img.shape[-1]} volumes")
    return ScanData(scan=scan, img=img, motion=motion, fd=framewise_displacement(motion))


def same_grid(img_a, img_b):
    return tuple(img_a.shape[:3]) == tuple(img_b.shape[:3]) and np.allclose(img_a.affine, img_b.affine, atol=1e-3)


def binary_mask(path):
    """One ROI image as a 3D binary NIfTI. Raises ScanSkip when the file is not 3D."""
    img = nib.load(str(path))
    data = np.squeeze(np.asarray(img.dataobj))
    if data.ndim != 3:
        raise ScanSkip(f"mask {Path(path).name} is not 3D")
    return nib.Nifti1Image((data > 0).astype(np.uint8), img.affine)


def union_masks(images):
    """Voxel-wise OR. A voxel that sits in several ROIs is kept once."""
    images = list(images)
    for other in images[1:]:
        if not same_grid(images[0], other):
            raise GridMismatch("the ROI masks of this scan are not on one voxel grid")
    data = np.logical_or.reduce([np.asarray(img.dataobj) > 0 for img in images])
    if not np.any(data):
        raise ScanSkip("the combined ROI mask is empty")
    return nib.Nifti1Image(data.astype(np.uint8), images[0].affine)


def load_roi_mask(scan, bold_img, save=True, check_grid=True):
    """This BOLD's combined ROI mask.

    With ``native_rois``, the bilateral masks of this acquisition are OR-ed together
    and written to ``scan.mask_path``. Without them, ``scan.mask_path`` is read as-is.
    ``check_grid`` requires that union to lie on ``bold_img``.
    """
    if scan.mask_error:
        raise ScanSkip(scan.mask_error)
    if scan.mask_sources:
        parts = []
        for path in scan.mask_sources:
            img = binary_mask(path)
            if check_grid and bold_img is not None and not same_grid(img, bold_img):
                raise GridMismatch(f"mask {path.name} is not on the grid of {scan.bold_path.name} ({path.parent})")
            parts.append(img)
        mask_img = union_masks(parts)
        if save:
            scan.mask_path.parent.mkdir(parents=True, exist_ok=True)
            mask_img.to_filename(str(scan.mask_path))
            sidecar = scan.mask_path.with_name(scan.mask_path.name.replace(".nii.gz", ".json"))
            sidecar.write_text(json.dumps({
                "scan": scan.name,
                "acquisition": scan.acquisition,
                "n_voxels": int((np.asarray(mask_img.dataobj) > 0).sum()),
                "sources": [str(path) for path in scan.mask_sources],
            }, indent=2))
        return mask_img
    if not scan.mask_path.exists():
        raise ScanSkip(f"mask not found ({scan.mask_path.name})")
    mask_img = binary_mask(scan.mask_path)
    if not same_grid(mask_img, bold_img):
        raise GridMismatch(f"mask {scan.mask_path.name} is not on the grid of {scan.bold_path.name}")
    return mask_img


def mask_on_bold(scan, bold_shape, bold_affine):
    """Union of this scan's ROI masks, checked against a BOLD header. Returns (problems, n_voxels)."""
    if scan.mask_error:
        return [scan.mask_error], 0
    if not scan.mask_sources:
        if not scan.mask_path.exists():
            return [f"mask not found ({scan.mask_path.name})"], 0
        img = binary_mask(scan.mask_path)
        aligned = tuple(img.shape[:3]) == tuple(bold_shape) and np.allclose(img.affine, bold_affine, atol=1e-3)
        if not aligned:
            return [f"mask {scan.mask_path.name} is not on the grid of the BOLD"], 0
        return [], int((np.asarray(img.dataobj) > 0).sum())
    arrays = []
    problems = []
    for path in scan.mask_sources:
        img = binary_mask(path)
        aligned = tuple(img.shape[:3]) == tuple(bold_shape) and np.allclose(img.affine, bold_affine, atol=1e-3)
        if not aligned:
            problems.append(f"{path.name} is not on the grid of the BOLD ({path.parent.name})")
            continue
        arrays.append(np.asarray(img.dataobj) > 0)
    if problems:
        return problems, 0
    return [], int(np.logical_or.reduce(arrays).sum())


def build_feature_mask(mask_imgs):
    """Voxels shared by all masks (the decoder features)."""
    mask_imgs = list(mask_imgs)
    for other in mask_imgs[1:]:
        if not same_grid(mask_imgs[0], other):
            raise GridMismatch("the training scans do not share one voxel grid")
    data = np.logical_and.reduce([np.asarray(img.dataobj) > 0 for img in mask_imgs])
    if not data.any():
        raise ValueError("the masks of the training scans have no voxel in common")
    return nib.Nifti1Image(data.astype(np.uint8), mask_imgs[0].affine)


def place_on_grid(data, mask_img, target_img):
    """Put ``data`` and its own mask onto ``target_img``.

    The mask is the one built for this scan. When that scan was acquired on another
    grid, both the BOLD and the mask are resampled with the NIfTI affine (continuous
    for the BOLD, nearest for the mask). A scan already on the target grid is unchanged.
    """
    from nilearn.image import resample_to_img

    def resample(img, target, interpolation):
        return resample_to_img(
            img, target, interpolation=interpolation, force_resample=True, copy_header=True,
        )

    if not same_grid(mask_img, data.img):
        data = ScanData(data.scan, resample(data.img, mask_img, "continuous"), data.motion, data.fd)
    if same_grid(mask_img, target_img):
        return data, mask_img, False
    moved = resample(data.img, target_img, "continuous")
    mask = resample(mask_img, target_img, "nearest")
    mask = nib.Nifti1Image((np.asarray(mask.dataobj) > 0).astype(np.uint8), target_img.affine, target_img.header)
    return ScanData(data.scan, moved, data.motion, data.fd), mask, True


def covered_columns(feature_mask_img, own_mask_img):
    """For each decoder voxel (column of X), whether it lies inside the scan's own mask."""
    if not same_grid(feature_mask_img, own_mask_img):
        raise GridMismatch("scan grid differs from the training grid")
    feature = np.asarray(feature_mask_img.dataobj) > 0
    own = np.asarray(own_mask_img.dataobj) > 0
    return own[feature]


def extract_features(data, sample_idx, masker, covered=None, feature_mean=None):
    """Smoothed, detrended, motion-regressed signal of the decoder voxels at ``sample_idx``."""
    if not same_grid(data.img, masker.mask_img_):
        raise GridMismatch(f"{data.scan.bold_path.name} is not on the training voxel grid")
    X = masker.transform(data.img, confounds=data.motion, sample_mask=np.asarray(sample_idx, dtype=int))
    if covered is not None and feature_mean is not None and not np.all(covered):
        X[:, ~covered] = np.asarray(feature_mean)[~covered]
    return X


def scan_labels(data, config, spec, label_mode, events=None, categories=None):
    """HRF-shifted label of every TR of a scan ("exclude" when unlabelled) and its hotel id."""
    scan = data.scan
    if events is None:
        events = pd.read_csv(scan.events_path, sep="\t")
    categories = list(categories if categories is not None else spec["categories"])
    labels, category_mask, hotels, event_records = dec.create_shifted_labels_and_hotel_groups(
        events=events,
        n_volumes=data.n_volumes,
        tr=float(config["tr"]),
        delay=float(spec["hrf_delay"]),
        category_col="trial_type",
        hotel_col="hotel_id",
        label_mode=label_mode,
        categories=categories,
        qst_2_category=config["qst_2_category"],
    )
    return np.asarray(labels), np.asarray(category_mask, dtype=bool), np.asarray(hotels), event_records


def labelled_samples(data, config, spec, label_mode, masker, covered=None, feature_mean=None, events=None, categories=None):
    """Label the TRs of one scan from its events, keep the labelled / low-motion ones, extract X."""
    scan = data.scan
    labels, category_mask, hotels, event_records = scan_labels(data, config, spec, label_mode, events, categories)
    good_motion = data.fd < dec.fd_threshold_for(config)
    kept_tr = np.flatnonzero(category_mask & good_motion)
    if len(kept_tr):
        X = extract_features(data, kept_tr, masker, covered, feature_mean)
    else:
        X = np.empty((0, int((np.asarray(masker.mask_img_.dataobj) > 0).sum())), dtype=np.float32)
    run_number = int(scan.run) if scan.run is not None and str(scan.run).isdigit() else 0
    removed = dec.removed_volumes_table(
        n_volumes=data.n_volumes,
        labels=labels,
        category_mask=category_mask,
        good_motion=good_motion,
        hotel_groups=hotels,
        fd=data.fd,
        run=run_number,
        bold_file=scan.bold_path.name,
    )
    print(
        f"  {scan.name}: {len(kept_tr)}/{data.n_volumes} TRs kept "
        f"({int((~good_motion).sum())} motion, {int((~category_mask).sum())} unlabeled)"
    )
    return {
        "X": X,
        "y": labels[kept_tr],
        "hotel_id": hotels[kept_tr],
        "run": np.full(len(kept_tr), run_number, dtype=int),
        "kept_tr": kept_tr,
        "fd": data.fd[kept_tr],
        "removed": removed,
        "event_records": event_records,
        "n_volumes": data.n_volumes,
    }


def prepare_training_data(config, spec, subject):
    """Video scans -> feature mask (voxels common to all their masks) and the samples X, y."""
    scans = video_scans(config, subject)
    problems = []
    for scan in scans:
        problems.extend(f"{scan.name}: {problem}" for problem in scan_problems(scan, need_events=True))
    if problems:
        raise FileNotFoundError("Cannot train, missing inputs:\n  " + "\n  ".join(problems))
    datas = [load_scan(scan, need_events=True) for scan in scans]
    roi_masks = [load_roi_mask(data.scan, data.img) for data in datas]
    feature_mask = build_feature_mask(roi_masks)
    n_features = int((np.asarray(feature_mask.dataobj) > 0).sum())
    mask_table = pd.DataFrame({
        "scan": [data.scan.name for data in datas],
        "acquisition": [data.scan.acquisition for data in datas],
        "mask": [str(data.scan.mask_path) for data in datas],
        "sources": [";".join(str(path) for path in data.scan.mask_sources) for data in datas],
        "n_voxels_mask": [int((np.asarray(mask.dataobj) > 0).sum()) for mask in roi_masks],
        "n_voxels_feature_mask": n_features,
    })
    print(mask_table.to_string(index=False))
    masker = dec.make_masker(
        feature_mask,
        tr=float(config["tr"]),
        smoothing_fwhm=float(config["smoothing_fwhm"]),
        detrend=bool(config.get("detrend", True)),
    )
    parts = [labelled_samples(data, config, spec, spec["internal_label_mode"], masker) for data in datas]
    return {
        "scans": scans,
        "feature_mask": feature_mask,
        "masker": masker,
        "mask_table": mask_table,
        "X_runs": [part["X"] for part in parts],
        "y_runs": [part["y"] for part in parts],
        "hotel_groups": [part["hotel_id"] for part in parts],
        "run_groups": [part["run"] for part in parts],
        "kept_tr": [part["kept_tr"] for part in parts],
        "removed_tables": [part["removed"] for part in parts],
        "fd_runs": [part["fd"] for part in parts],
        "n_volumes": [part["n_volumes"] for part in parts],
    }
