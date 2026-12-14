#!/usr/bin/env python
"""Shared pieces of the video1 one-vs-rest decoder.

One mask per subject and ROI (cortex or hippocampus). Every scan is already in
that video1 space, so the same mask is applied to the video runs and to the
scans that are decoded later.

Signal of one scan, in this order (nilearn NiftiMasker):

    smoothing of the volume, when smoothing_fwhm is set
    mask the voxels
    detrend each voxel
    high-pass at 1/128 Hz (periods longer than 128 s removed)
    no standardisation, no low-pass

StandardScaler is inside each classifier and is fit only on that classifier's
training TRs (inside every leave-one-hotel-out fold, then again for the final fit).

Labels on the video runs (6 classes):

    map, landscape, sport, face, room, no-task
    no-task = a ``rest`` event lasting 10 s
    a TR is labelled when it falls in the event shifted by hrf_delay (4 s)
    map is a negative example only: it has no classifier unless it is listed in
    config["targets"]
"""
from __future__ import annotations

import json
import time
from pathlib import Path
import joblib
import nibabel as nib
import numpy as np
import pandas as pd
from nilearn.maskers import NiftiMasker
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC
from sklearn.utils.multiclass import _ovr_decision_function



HERE = Path(__file__).resolve().parent
NO_HOTEL = {"n/a", "nan", ""}
ROI_FILE = {
    "cortex": "ctx",
    "cortical": "ctx",
    "ctx": "ctx",
    "hippocampus": "hp",
    "hippocampal": "hp",
    "hp": "hp",
}
ROI_NAME = {"ctx": "cortex", "hp": "hippocampus"}


def log(t0, message):
    print(f"[{time.time() - t0:6.1f}s] {message}", flush=True)


def load_config(path):
    with open(path) as handle:
        config = json.load(handle)
    config["_config_path"] = str(Path(path).resolve())
    return config


def save_json(path, payload):
    Path(path).write_text(json.dumps(payload, indent=2) + "\n")


def subject_id(subject):
    return str(subject).strip().removeprefix("sub-")


def roi_name(roi):
    key = str(roi).strip().lower()
    if key not in ROI_FILE:
        raise ValueError(f"roi must be cortex or hippocampus, got {roi!r}")
    return ROI_NAME[ROI_FILE[key]]


def experiment_name(config):
    """Folder label. The 1/128 Hz fit keeps ``6class_delay4_C1`` so it is not overwritten.

    Turning the high-pass off adds ``_noHP``.
    """
    name = f"6class_delay{num_tag(config['hrf_delay'])}_C{num_tag(config['svc_C'])}"
    if high_pass_hz(config) is None:
        name = f"{name}_noHP"
    if str(config.get("label_events") or "video").strip().lower() == "question":
        name = f"{name}_qst"
    if str(config.get("svc_solver") or "libsvm").strip().lower() == "liblinear":
        name = f"{name}_liblinear"
    if str(config.get("scheme") or "ovr").strip().lower() == "multiclass":
        name = f"{name}_multiclass"
    return name


def num_tag(value):
    value = float(value)
    if value == int(value):
        return str(int(value))
    return str(value).replace(".", "p")


def output_dir(config, subject, roi):
    root = Path(config["output_root"])
    return root / roi_name(roi) / experiment_name(config) / f"sub-{subject_id(subject)}"


def subject_config(config, subject):
    subject = subject_id(subject)
    subjects = config["subjects"]
    if subject not in subjects:
        raise KeyError(f"sub-{subject} is not in config['subjects']")
    return subjects[subject]


def mask_path(config, subject, roi):
    """``mask_suffix`` of ``new`` selects ``sub-XX_ctx_mask_new.nii.gz``. Empty keeps the original mask.

    ``mask_stem`` replaces the ROI token. ``MTL`` selects ``sub-XX_MTL_mask.nii.gz``.
    """
    stem = str(config.get("mask_stem") or "").strip()
    token = stem if stem else ROI_FILE[str(roi).strip().lower()]
    tag = str(config.get("mask_suffix") or "").strip()
    extra = f"_{tag}" if tag else ""
    return Path(config["masks_dir"]) / f"sub-{subject_id(subject)}_{token}_mask{extra}.nii.gz"


def func_dir(config, subject):
    return Path(config["func_root"]) / f"sub-{subject_id(subject)}"


def bold_name(subject, session, task, run=None):
    name = f"sub-{subject_id(subject)}_ses-{session}_task-{task}"
    if run not in (None, ""):
        name = f"{name}_run-{run}"
    return f"{name}_on_video1.nii.gz"


def bold_registered_name(subject, session, task, run=None):
    """Same registered file when the name keeps ``_bold`` before ``_on_video1``."""
    return bold_name(subject, session, task, run).replace("_on_video1.nii.gz", "_bold_on_video1.nii.gz")


def ausub_name(subject, session, task, run=None):
    """SPM-preprocessed name. Video run 01 keeps this name: it is the video1 reference."""
    name = f"ausub-{subject_id(subject)}_ses-{session}_task-{task}"
    if run not in (None, ""):
        name = f"{name}_run-{run}"
    return f"{name}_bold.nii.gz"


def resolve_bold(config, subject, session, task, run=None, strict=False):
    """Path of one scan, and a note when the file is not the exact ``*_on_video1`` name.

    Video run 01 is the reference, so it is stored as ``ausub-*_bold.nii.gz`` and is
    already on the video1 grid. The other runs are ``sub-*_on_video1.nii.gz``.
    ``strict`` (the video runs) accepts only the requested run. Decoding falls back
    to the only file of that task in the session when the configured run is absent.
    """
    folder = func_dir(config, subject)
    subject = subject_id(subject)
    session = str(session)
    run = "" if run in (None, "") else str(run)
    candidates = []
    if run:
        candidates.append((folder / bold_name(subject, session, task, run), ""))
        candidates.append((folder / bold_registered_name(subject, session, task, run), "registered file keeps _bold in the name"))
        candidates.append((folder / ausub_name(subject, session, task, run), "ausub preprocessed file, already in video1 space"))
    candidates.append((folder / bold_name(subject, session, task, None), "" if not run else f"no run entity in the file name (config run {run})"))
    candidates.append((folder / bold_registered_name(subject, session, task, None), "registered file keeps _bold in the name, no run entity"))
    candidates.append((folder / ausub_name(subject, session, task, None), "ausub preprocessed file, no run entity"))
    for path, note in candidates:
        if path.is_file():
            return path, note
    matches = sorted(folder.glob(f"sub-{subject}_ses-{session}_task-{task}*_on_video1.nii.gz"))
    matches += sorted(folder.glob(f"ausub-{subject}_ses-{session}_task-{task}*_bold.nii.gz"))
    matches = [path for path in matches if path.is_file() and not path.name.startswith(".")]
    if not strict and len(matches) == 1:
        return matches[0], f"config run {run or 'none'} not found; using {matches[0].name}"
    tried = ", ".join(path.name for path, _ in candidates[:2 if run else 2])
    extra = "" if strict or not matches else f"; other files: {', '.join(path.name for path in matches)}"
    return None, f"missing {task} ses-{session} run-{run or 'none'} (tried {tried}{extra})"


def bids_stem(bold_path):
    """BIDS file stem (``sub-06_ses-01_task-video_run-01``) of a functional file."""
    name = bold_path.name
    if name.startswith("ausub-"):
        stem = name.replace(".nii.gz", "")
        if stem.endswith("_bold"):
            stem = stem[: -len("_bold")]
        return "sub-" + stem[len("ausub-"):]
    for suffix in ("_bold_on_video1.nii.gz", "_on_video1.nii.gz"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return name.replace(".nii.gz", "")


def events_path(config, bold_path):
    """BIDS events for a functional file. Rest scans often have none."""
    stem = bids_stem(bold_path)
    subject, session = stem.split("_")[:2]
    folder = Path(config["dataset_root"]) / subject / session / "func"
    exact = folder / f"{stem}_events.tsv"
    if exact.is_file():
        return exact
    if "_run-" in stem:
        base = stem.split("_run-")[0]
        alt = folder / f"{base}_events.tsv"
        if alt.is_file():
            return alt
    return exact


def video_scans(config, subject):
    """Video runs, selected the same way as the video GLM.

    The first run is the ausub reference (``ausub-*_bold.nii.gz``). Each later run is
    exactly one registered file, ``*_on_video1.nii.gz`` or ``*_bold_on_video1.nii.gz``.
    Sub-24 has three runs: 01, then 03 and 04 (the split second run).
    """
    info = subject_config(config, subject)
    session = str(info.get("video_session", config["video_session"]))
    task = config["video_task"]
    runs = [str(run) for run in info["video_runs"]]
    if len(runs) < 2:
        raise FileNotFoundError(f"sub-{subject_id(subject)}: video training needs at least two runs, got {runs or 'none'}")
    subject = subject_id(subject)
    folder = func_dir(config, subject)
    first = runs[0]
    reference = folder / ausub_name(subject, session, task, first)
    if not reference.is_file():
        raise FileNotFoundError(f"sub-{subject}: missing video1 reference {reference.name}")
    scans = [{
        "role": f"video_run-{first}", "session": session, "task": task, "run": first,
        "bold": reference, "note": "ausub reference, video1 space",
    }]
    for run in runs[1:]:
        names = [
            folder / bold_name(subject, session, task, run),
            folder / bold_registered_name(subject, session, task, run),
        ]
        found = [path for path in names if path.is_file()]
        if len(found) != 1:
            present = ", ".join(path.name for path in sorted(folder.glob("*task-video*")) if path.is_file() and not path.name.startswith(".")) or "none"
            raise FileNotFoundError(
                f"sub-{subject}: run {run} registered to run {first} matched {len(found)} of "
                f"{names[0].name}, {names[1].name}; video files there: {present}"
            )
        scans.append({
            "role": f"video_run-{run}", "session": session, "task": task, "run": run,
            "bold": found[0], "note": "registered to the video1 reference",
        })
    return scans


def rest_scans(config, subject):
    """pre / post / post_second. A missing file is returned with bold=None."""
    info = subject_config(config, subject)
    scans = []
    folder = func_dir(config, subject)
    for item in info["rest"]:
        named = str(item.get("file") or "").strip()
        if named:
            path = folder / named
            if path.is_file():
                note = "file named in the config"
            else:
                path, note = None, f"missing {named}"
        else:
            path, note = resolve_bold(config, subject, item["session"], config["rest_task"], item.get("run") or None, strict=False)
        scans.append({
            "role": item["role"],
            "session": str(item["session"]),
            "task": config["rest_task"],
            "run": "" if not item.get("run") else str(item["run"]),
            "bold": path,
            "note": note,
            "n_volumes_keep": info.get("rest_n_volumes")})
    return scans


def discover_scans(config, subject, task):
    """Every registered file of this task (memoryT, memoryP, localiser)."""
    folder = func_dir(config, subject)
    subject = subject_id(subject)
    scans = []
    for path in sorted(folder.glob(f"sub-{subject}_ses-*_task-{task}*_on_video1.nii.gz")):
        if not path.is_file() or path.name.startswith("."):
            continue
        stem = path.name.replace("_on_video1.nii.gz", "")
        parts = stem.split("_")
        session = parts[1].removeprefix("ses-")
        run = ""
        for part in parts:
            if part.startswith("run-"):
                run = part.removeprefix("run-")
        role = f"ses-{session}" + (f"_run-{run}" if run else "")
        scans.append({"role": role, "session": session, "task": task, "run": run, "bold": path, "note": ""})
    return scans


def same_grid(img_a, img_b):
    return tuple(img_a.shape[:3]) == tuple(img_b.shape[:3]) and np.allclose(img_a.affine, img_b.affine, atol=1e-3)

def high_pass_hz(config):
    """Butterworth cutoff in Hz. ``high_pass_period_sec`` of 128 is 1/128 Hz. 0 or null turns it off."""
    period = config.get("high_pass_period_sec", 128)
    if period in (None, "", 0, 0.0):
        return None
    return 1.0 / float(period)


def smoothing_fwhm(config):
    """FWHM in mm. 0 or null means the volumes are not smoothed."""
    fwhm = config.get("smoothing_fwhm")
    if fwhm in (None, "", 0, 0.0):
        return 0.0
    return float(fwhm)


def make_masker(mask_img, config):
    """Smooth, mask, detrend, then high-pass. No standardisation and no low-pass.

    Training and decoding both use this, so the cutoff is the same on the video runs and on rest.
    """
    fwhm = smoothing_fwhm(config)
    fwhm = None if fwhm == 0.0 else fwhm
    masker = NiftiMasker(
        mask_img=mask_img,
        detrend=bool(config["detrend"]),
        standardize=False,
        high_pass=high_pass_hz(config),
        low_pass=None,
        smoothing_fwhm=fwhm,
        t_r=float(config["tr"]),
    )
    masker.fit()
    return masker

def n_volumes(bold_path):
    return int(nib.load(str(bold_path)).shape[-1])

def extract(masker, bold_path, n_keep=None):
    """Masked, detrended signal. ``n_keep`` drops volumes after that index (long rests)."""
    img = nib.load(str(bold_path))
    if not same_grid(img, masker.mask_img_):
        raise ValueError(f"{Path(bold_path).name} is not on the mask grid {tuple(masker.mask_img_.shape)}")
    total = int(img.shape[-1])
    if n_keep is not None and int(n_keep) < total:
        img = img.slicer[..., : int(n_keep)]
    signal = np.asarray(masker.transform(img), dtype=np.float32)
    return signal, total


def parse_hotel(value):
    if pd.isna(value):
        return None
    text = str(value).strip().lower()
    if text in NO_HOTEL:
        return None
    return int(float(value))


QUESTION_CATEGORY = {
    "memory_qst_f": "face",
    "memory_qst_l": "landscape",
    "memory_qst_r": "room",
    "memory_qst_s": "sport",
}


def classify_question(event):
    """Memory question for one category. Emotional questions are not labelled."""
    trial = str(event["trial_type"]).strip().lower()
    hotel = parse_hotel(event["hotel_id"])
    category = QUESTION_CATEGORY.get(trial)
    if hotel is None or category is None:
        return None, None
    return category, hotel


def classify_event(event, categories, no_task):
    """(category, hotel_id) of one video event, or (None, None)."""
    trial = str(event["trial_type"]).strip().lower()
    hotel = parse_hotel(event["hotel_id"])
    if hotel is None:
        return None, None
    if trial in categories and trial != "no-task":
        return trial, hotel
    if "no-task" in categories and trial == str(no_task["trial_type"]).lower():
        duration = float(event["duration"])
        if abs(duration - float(no_task["duration"])) <= float(no_task["tolerance"]):
            return "no-task", hotel
    return None, None


def label_volumes(events, n_volumes, tr, delay, categories, no_task, label_events="video"):
    """Label and hotel of every TR. Unlabelled TRs have an empty label and hotel -1.

    ``question`` labels the memory questions (memory_qst_F/L/R/S) instead of the video clips.
    """
    labels = np.full(n_volumes, "", dtype=object)
    hotels = np.full(n_volumes, -1, dtype=int)
    times = np.arange(n_volumes) * float(tr)
    mode = str(label_events or "video").strip().lower()
    for _, event in events.iterrows():
        if mode == "question":
            category, hotel = classify_question(event)
        else:
            category, hotel = classify_event(event, categories, no_task)
        if category is None:
            continue
        start = float(event["onset"]) + float(delay)
        stop = start + float(event["duration"])
        hit = (times >= start) & (times < stop)
        if not np.any(hit):
            continue
        labels[hit] = category
        hotels[hit] = hotel
    return labels, hotels


def localiser_blocks(events, categories):
    """One row per block of consecutive images of the same category."""
    content = [category for category in categories if category != "no-task"]
    rows = []
    current = None
    block_id = 1
    for _, event in events.iterrows():
        trial = str(event.get("trial_type", "")).strip().lower()
        category = str(event.get("category", "")).strip().lower()
        if trial != "image_display" or category not in content:
            continue
        onset = float(event["onset"])
        stop = onset + float(event["duration"])
        if current is not None and category == current["trial_type"]:
            current["stop"] = stop
            continue
        if current is not None:
            current["duration"] = current["stop"] - current["onset"]
            rows.append(current)
            block_id += 1
        current = {"onset": onset, "stop": stop, "trial_type": category, "hotel_id": block_id, "duration": 0.0}
    if current is not None:
        current["duration"] = current["stop"] - current["onset"]
        rows.append(current)
    return pd.DataFrame(rows, columns=["onset", "duration", "trial_type", "hotel_id"])


def _logistic_positive(decision, slope, intercept):
    """P(class 1) = sigmoid(slope * decision + intercept)."""
    z = np.asarray(decision, dtype=float) * float(slope) + float(intercept)
    p = np.empty_like(z, dtype=float)
    pos = z >= 0
    p[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    p[~pos] = np.exp(z[~pos]) / (1.0 + np.exp(z[~pos]))
    return np.clip(p, MIN_PROB, 1.0 - MIN_PROB)


class PlattLinearSVC(BaseEstimator, ClassifierMixin):
    """Linear SVC solved by liblinear, with a logistic map from the decision value to a probability.

    libsvm's probability fit does not return for sub-17 cortex at C=1 with the high-pass.
    """

    def __init__(self, C=1.0, class_weight="balanced", max_iter=2000, random_state=0):
        self.C = C
        self.class_weight = class_weight
        self.max_iter = max_iter
        self.random_state = random_state

    def fit(self, X, y):
        self.svc_ = LinearSVC(
            C=float(self.C),
            class_weight=self.class_weight,
            dual=True,
            loss="squared_hinge",
            tol=1e-3,
            max_iter=int(self.max_iter),
            random_state=self.random_state,
        )
        self.svc_.fit(X, y)
        decision = self.svc_.decision_function(X).reshape(-1, 1)
        platt = LogisticRegression(C=1e12, solver="lbfgs", max_iter=1000)
        platt.fit(decision, y)
        self.classes_ = np.asarray(self.svc_.classes_)
        self.coef_ = np.asarray(self.svc_.coef_)
        self.intercept_ = np.asarray(self.svc_.intercept_)
        self.probA_ = np.array([float(platt.coef_[0, 0])])
        self.probB_ = np.array([float(platt.intercept_[0])])
        self.n_support_ = np.array([int(np.sum(np.abs(decision) <= 1.0))])
        return self

    def decision_function(self, X):
        return self.svc_.decision_function(X)

    def predict(self, X):
        return self.svc_.predict(X)

    def predict_proba(self, X):
        p1 = _logistic_positive(self.decision_function(X), self.probA_[0], self.probB_[0])
        return np.column_stack([1.0 - p1, p1])


def build_classifier(config):
    solver = str(config.get("svc_solver") or "libsvm").strip().lower()
    C = float(config["svc_C"])
    seed = int(config["random_state"])
    if solver == "liblinear":
        clf = PlattLinearSVC(C=C, class_weight="balanced", max_iter=2000, random_state=seed)
    else:
        multiclass = str(config.get("scheme") or "ovr").strip().lower() == "multiclass"
        clf = SVC(
            kernel="linear",
            C=C,
            class_weight="balanced",
            probability=True,
            decision_function_shape="ovr",
            break_ties=multiclass,
            random_state=seed,
        )
    return Pipeline([("scaler", StandardScaler()), ("svc", clf)])


# A linear SVC is the scaler plus the hyperplane plus two Platt parameters.
# Keeping the support vectors would be ~1 GB per cortical classifier.

MIN_PROB = 1e-7


def _sigmoid_predict(decision_value, prob_a, prob_b):
    f_apb = decision_value * prob_a + prob_b
    out = np.empty_like(f_apb, dtype=float)
    pos = f_apb >= 0
    out[pos] = np.exp(-f_apb[pos]) / (1.0 + np.exp(-f_apb[pos]))
    out[~pos] = 1.0 / (1.0 + np.exp(f_apb[~pos]))
    return out


def _two_class_coupling(r01):
    """libsvm two-class coupling: probability of the first label for one sample."""
    r10 = 1.0 - r01
    q = [[r10 * r10, -r10 * r01], [-r10 * r01, r01 * r01]]
    p = [0.5, 0.5]
    eps = 0.005 / 2
    for _ in range(100):
        qp = [q[t][0] * p[0] + q[t][1] * p[1] for t in range(2)]
        pqp = p[0] * qp[0] + p[1] * qp[1]
        if max(abs(qp[0] - pqp), abs(qp[1] - pqp)) < eps:
            break
        for t in range(2):
            diff = (-qp[t] + pqp) / q[t][t]
            p[t] += diff
            pqp = (pqp + diff * (diff * q[t][t] + 2 * qp[t])) / (1 + diff) / (1 + diff)
            for j in range(2):
                qp[j] = (qp[j] + diff * q[t][j]) / (1 + diff)
                p[j] /= 1 + diff
    return p[0]


class CompactLinearSVC:
    """decision_function and predict_proba of a fitted Pipeline(StandardScaler, linear SVC)."""

    def __init__(self, mean_, scale_, coef_, intercept_, prob_a_, prob_b_, classes_, C, n_support_, proba_mode="libsvm"):
        self.mean_ = np.asarray(mean_, dtype=np.float64)
        self.scale_ = np.asarray(scale_, dtype=np.float64)
        self.coef_ = np.asarray(coef_, dtype=np.float64)
        self.intercept_ = float(intercept_)
        self.prob_a_ = float(prob_a_)
        self.prob_b_ = float(prob_b_)
        self.classes_ = np.asarray(classes_)
        self.C = float(C)
        self.n_support_ = int(n_support_)
        self.proba_mode = proba_mode

    def _scaled(self, X):
        X = np.asarray(X)
        if X.ndim != 2 or X.shape[1] != self.coef_.size:
            raise ValueError(f"X has shape {getattr(X, 'shape', None)}, expected (n, {self.coef_.size})")
        return (X - self.mean_) / self.scale_

    def decision_function(self, X):
        return self._scaled(X) @ self.coef_ + self.intercept_

    def predict_proba(self, X):
        decision = np.atleast_1d(self.decision_function(X))
        if getattr(self, "proba_mode", "libsvm") == "logistic":
            p1 = _logistic_positive(decision, self.prob_a_, self.prob_b_)
            return np.column_stack([1.0 - p1, p1])
        pairwise = np.clip(_sigmoid_predict(-decision, self.prob_a_, self.prob_b_), MIN_PROB, 1.0 - MIN_PROB)
        p_first = np.array([_two_class_coupling(value) for value in pairwise])
        return np.column_stack([p_first, 1.0 - p_first])
    def positive_proba(self, X):
        return self.predict_proba(X)[:, 1]

def predict(self, X):
        return self.classes_[(self.decision_function(X) > 0).astype(int)]
def compact_classifier(pipeline, X_check, atol=1e-5):
    """Drop the support vectors. Raise if the compact form disagrees on ``X_check``."""
    scaler = pipeline.named_steps["scaler"]
    svc = pipeline.named_steps["svc"]
    classes = np.asarray(svc.classes_)
    if classes.tolist() != [0, 1]:
        raise ValueError(f"Expected classes [0, 1], got {classes.tolist()}")
    compact = CompactLinearSVC(
        mean_=scaler.mean_,
        scale_=scaler.scale_,
        coef_=np.asarray(svc.coef_)[0],
        intercept_=float(svc.intercept_[0]),
        prob_a_=float(svc.probA_[0]),
        prob_b_=float(svc.probB_[0]),
        classes_=classes,
        C=float(svc.C),
        n_support_=int(np.sum(svc.n_support_)),
        proba_mode="logistic" if isinstance(svc, PlattLinearSVC) else "libsvm",
    )
    X_check = np.asarray(X_check)[:500]
    d_diff = float(np.max(np.abs(pipeline.decision_function(X_check) - compact.decision_function(X_check))))
    p_diff = float(np.max(np.abs(pipeline.predict_proba(X_check) - compact.predict_proba(X_check))))
    if d_diff > atol or p_diff > atol:
        raise RuntimeError(f"Compact classifier differs from sklearn (decision {d_diff:.2e}, proba {p_diff:.2e})")
    return compact


def _multiclass_probability(pairwise):
    """libsvm Wu coupling. ``pairwise[i, j]`` is P(class i over class j)."""
    k = pairwise.shape[0]
    Q = np.zeros((k, k), dtype=float)
    for t in range(k):
        for j in range(t):
            Q[t, t] += pairwise[j, t] * pairwise[j, t]
            Q[t, j] = Q[j, t]
        for j in range(t + 1, k):
            Q[t, t] += pairwise[j, t] * pairwise[j, t]
            Q[t, j] = -pairwise[j, t] * pairwise[t, j]
    p = np.full(k, 1.0 / k)
    eps = 0.005 / k
    Qp = Q @ p
    pQp = float(p @ Qp)
    for _ in range(max(100, k)):
        if np.max(np.abs(Qp - pQp)) < eps:
            break
        for t in range(k):
            diff = (-Qp[t] + pQp) / Q[t, t]
            p[t] += diff
            pQp = (pQp + diff * (diff * Q[t, t] + 2 * Qp[t])) / (1 + diff) / (1 + diff)
            Qp = (Qp + diff * Q[t]) / (1 + diff)
            p = p / (1 + diff)
    return p


def _ovo_class_proba(decision, prob_a, prob_b):
    """Class probabilities from one-vs-one decisions. Columns follow ``classes_`` order."""
    decision = np.atleast_2d(np.asarray(decision, dtype=float))
    n_pairs = decision.shape[1]
    n_classes = int(round((1 + np.sqrt(1 + 8 * n_pairs)) / 2))
    if n_classes * (n_classes - 1) // 2 != n_pairs:
        raise ValueError(f"{n_pairs} pairwise decisions is not a complete set of classes")
    # libsvm applies the Platt sigmoid to its own decision value. sklearn's
    # binary decision_function has the opposite sign, which is why the binary
    # compact classifier negates it. The one-vs-one values do not.
    sigmoid = np.clip(_sigmoid_predict(decision, prob_a, prob_b), MIN_PROB, 1.0 - MIN_PROB)
    out = np.empty((decision.shape[0], n_classes), dtype=float)
    for sample in range(decision.shape[0]):
        pair = np.full((n_classes, n_classes), 0.5)
        k = 0
        for i in range(n_classes):
            for j in range(i + 1, n_classes):
                pair[i, j] = sigmoid[sample, k]
                pair[j, i] = 1.0 - sigmoid[sample, k]
                k += 1
        out[sample] = _multiclass_probability(pair)
    return out


class CompactMultiSVC:
    """decision_function and predict_proba of one linear multi-class SVC, without support vectors.

    libsvm trains this as one-vs-one. ``decision_function`` returns one score per class,
    in ``classes_`` order, using sklearn's vote-plus-confidence transform of those pairs.
    """

    def __init__(self, mean_, scale_, coef_, intercept_, prob_a_, prob_b_, classes_, C, n_support_):
        self.mean_ = np.asarray(mean_, dtype=np.float64)
        self.scale_ = np.asarray(scale_, dtype=np.float64)
        self.coef_ = np.asarray(coef_, dtype=np.float64)
        self.intercept_ = np.asarray(intercept_, dtype=np.float64).reshape(-1)
        self.prob_a_ = np.asarray(prob_a_, dtype=np.float64).reshape(-1)
        self.prob_b_ = np.asarray(prob_b_, dtype=np.float64).reshape(-1)
        self.classes_ = np.asarray(classes_)
        self.C = float(C)
        self.n_support_ = int(n_support_)

    def _scaled(self, X):
        X = np.asarray(X)
        if X.ndim != 2 or X.shape[1] != self.coef_.shape[1]:
            raise ValueError(f"X has shape {getattr(X, 'shape', None)}, expected (n, {self.coef_.shape[1]})")
        return (X - self.mean_) / self.scale_

    def pairwise_decision(self, X):
        return self._scaled(X) @ self.coef_.T + self.intercept_

    def decision_function(self, X):
        pairwise = np.atleast_2d(self.pairwise_decision(X))
        return _ovr_decision_function(pairwise < 0, -pairwise, len(self.classes_))

    def predict_proba(self, X):
        return _ovo_class_proba(self.pairwise_decision(X), self.prob_a_, self.prob_b_)

    def predict(self, X):
        return self.classes_[np.argmax(self.decision_function(X), axis=1)]


class MultiClassColumn:
    """One class column of a CompactMultiSVC. Scoring matches the binary classifiers."""

    def __init__(self, model, class_name):
        self.model = model
        self.class_name = str(class_name)
        match = np.where(np.asarray(model.classes_).astype(str) == self.class_name)[0]
        if match.size != 1:
            raise ValueError(f"{class_name!r} is not one of {list(model.classes_)}")
        self.index_ = int(match[0])
        self.C = float(model.C)
        self.n_support_ = int(model.n_support_)

    def decision_function(self, X):
        return np.asarray(self.model.decision_function(X))[:, self.index_]

    def predict_proba(self, X):
        positive = self.positive_proba(X)
        return np.column_stack([1.0 - positive, positive])

    def positive_proba(self, X):
        return np.asarray(self.model.predict_proba(X))[:, self.index_]


def compact_multiclass(pipeline, X_check, atol=1e-5):
    """Drop the support vectors of a multi-class linear SVC. Raise if ``X_check`` disagrees."""
    scaler = pipeline.named_steps["scaler"]
    svc = pipeline.named_steps["svc"]
    classes = np.asarray(svc.classes_)
    if len(classes) < 3:
        raise ValueError(f"Expected a multi-class SVC, got classes {classes.tolist()}")
    compact = CompactMultiSVC(
        mean_=scaler.mean_,
        scale_=scaler.scale_,
        coef_=np.asarray(svc.coef_),
        intercept_=np.asarray(svc.intercept_),
        prob_a_=np.asarray(svc.probA_),
        prob_b_=np.asarray(svc.probB_),
        classes_=classes,
        C=float(svc.C),
        n_support_=int(np.sum(svc.n_support_)),
    )
    X_check = np.asarray(X_check)[:500]
    d_diff = float(np.max(np.abs(pipeline.decision_function(X_check) - compact.decision_function(X_check))))
    p_diff = float(np.max(np.abs(pipeline.predict_proba(X_check) - compact.predict_proba(X_check))))
    y_diff = int(np.sum(pipeline.predict(X_check) != compact.predict(X_check)))
    if d_diff > atol or p_diff > atol or y_diff:
        raise RuntimeError(
            f"Compact multi-class SVC differs from sklearn "
            f"(decision {d_diff:.2e}, proba {p_diff:.2e}, {y_diff} label mismatches)"
        )
    return compact


def classifier_path(folder, subject, roi, target):
    return Path(folder) / "classifiers" / f"sub-{subject_id(subject)}_roi-{roi_name(roi)}_category-{target}.joblib"


def load_classifiers(folder, subject, roi, targets):
    loaded = {}
    missing = []
    for target in targets:
        path = classifier_path(folder, subject, roi, target)
        if not path.is_file():
            missing.append(str(path))
        else:
            loaded[target] = joblib.load(path)
    if missing:
        raise FileNotFoundError("Missing classifiers (train this subject first):\n  " + "\n  ".join(missing))
    return loaded


def score_matrix(X, classifiers):
    """Probabilities and decision values, columns in ``classifiers`` order. Shape (n_TRs, n_targets)."""
    proba = np.column_stack([clf.positive_proba(X) for clf in classifiers.values()])
    decision = np.column_stack([clf.decision_function(X) for clf in classifiers.values()])
    return proba, decision
