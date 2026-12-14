"""Helpers the native GLM used to take from ``linear_decoder``.

Subject ids, paths, the hippocampal ROI block, and the scan records
(motion, events, masks) live here so ``code/glm`` does not import that folder.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import nibabel as nib
import numpy as np

HERE = Path(__file__).resolve().parent

FD_RADIUS_MM = 50.0
DEFAULT_MASK_TEMPLATE = "{masks_dir}/sub-{subject}/{scan}_desc-{mask_label}_mask.nii.gz"
TASK_ACQUISITIONS = {"localiser": "localiser", "memoryP": "memoryP", "memoryT": "memoryT"}
ROI_ALIASES = {
    "cortical": "cortical",
    "hippocampal": "hippocampal",
    "hippocampus": "hippocampal",
    "hip": "hippocampal",
}


def normalize_subject(subject):
    """``sub-06`` and ``06`` both become ``06``."""
    return str(subject).strip().removeprefix("sub-")


def resolve_path(path, base_dir=HERE):
    path = Path(path)
    if path.is_absolute():
        return path
    return (Path(base_dir) / path).resolve()


def canonicalize_roi(roi):
    key = str(roi).strip().lower()
    if key not in ROI_ALIASES:
        raise ValueError(f"roi must be 'cortical' or 'hippocampal', got {roi!r}")
    return ROI_ALIASES[key]


def apply_roi_config(config, roi):
    """Copy one ``config['rois']`` block (mask label, native ROI folders) onto the config."""
    roi = canonicalize_roi(roi)
    rois = config.get("rois") or {}
    if roi not in rois:
        raise ValueError(f"ROI {roi!r} is not defined in config['rois']")
    merged = dict(config)
    merged["roi"] = roi
    for key, value in rois[roi].items():
        merged[key] = value
    return merged


def rest_sessions_for_subject(config, subject):
    """Default rest sessions, with optional per-subject overrides."""
    default = list(config.get("rest_sessions", ["01", "01", "02"]))
    overrides = config.get("rest_sessions_overrides", {}) or {}
    if subject in overrides:
        return [str(session) for session in overrides[subject]]
    return [str(session) for session in default]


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


def masks_root(config):
    return resolve_path(config["masks_dir"])


def mask_path_for(config, subject, session, task, run, name):
    template = config.get("mask_template", DEFAULT_MASK_TEMPLATE)
    return Path(template.format(
        masks_dir=str(resolve_path(config["masks_dir"])),
        subject=subject,
        session=session,
        task=task,
        run="" if run is None else run,
        scan=name,
        roi=config.get("roi", ""),
        mask_label=config.get("mask_label", config.get("roi", "")),
        acquisition="",
    ))


def acquisition_name(config, subject, session, task, run, name):
    """Mask-folder name for one BOLD (video1, rest2, localiser, ...)."""
    subject = normalize_subject(subject)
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
        sessions = rest_sessions_for_subject(config, subject)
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
    """Bilateral ``*LR.nii.gz`` files for this scan, and where their union is saved."""
    subject = normalize_subject(subject)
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


def make_scan(config, subject, session, task, run, role):
    """Build the paths of one scan. The ``run`` entity is dropped when no file carries it."""
    subject = normalize_subject(subject)
    session = str(session)
    run = None if run in (None, "") else str(run)
    prefix = config.get("preproc_prefix", "au")
    func = resolve_path(config["preproc_root"]) / f"sub-{subject}" / f"ses-{session}" / "func"
    file_run = run
    if run is not None and not (func / f"{prefix}{scan_name(subject, session, task, run)}_bold.nii.gz").exists():
        if (func / f"{prefix}{scan_name(subject, session, task, None)}_bold.nii.gz").exists():
            file_run = None
    name = scan_name(subject, session, task, run)
    file_stem = scan_name(subject, session, task, file_run)
    raw_func = resolve_path(config["dataset_root"]) / f"sub-{subject}" / f"ses-{session}" / "func"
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
        mask_error=mask_error,
    )


def discover_scans(config, subject, task):
    """Every preprocessed scan of ``task`` found on disk for this subject."""
    subject = normalize_subject(subject)
    prefix = config.get("preproc_prefix", "au")
    root = resolve_path(config["preproc_root"]) / f"sub-{subject}"
    pattern = re.compile(
        rf"^{re.escape(prefix)}sub-{re.escape(subject)}_ses-(?P<ses>[^_]+)_task-{re.escape(task)}"
        rf"(?:_run-(?P<run>[^_]+))?_bold\.nii(?:\.gz)?$"
    )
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
    """One ROI image as a 3D binary NIfTI."""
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
    """This BOLD's combined ROI mask, or ``scan.mask_path`` when no source list is set."""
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
