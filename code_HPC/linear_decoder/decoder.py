#!/usr/bin/env python
"""
Helpers shared by binary_decoder.py, scans.py and decoding.py: experiment names and
specifications (``6class_delay4_C1``), config handling, event labelling (HRF-delayed
boxcar, hotel groups, no-task = 10 s ``rest``), the classifier and the output naming.
"""

from __future__ import annotations
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from nilearn.maskers import NiftiMasker
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

HERE = Path(__file__).resolve().parent
NO_HOTEL = {"n/a", "nan", ""}
N_CLASSES_ALLOWED = (4, 5, 6)
HRF_DELAYS_S = (0.0, 4.0)
SVC_C_ALLOWED = (1.0, 0.1, 0.01, 0.001)
NO_TASK_LABEL = "no-task"
# The only no-task events are the ``rest`` events lasting 10 s.
NO_TASK_TRIAL_TYPE = "rest"
NO_TASK_DURATION_S = 10.0
NO_TASK_DURATION_TOL_S = 0.5
LABEL_MODE_ALIASES = {
    "video": "video",
    "simple_labelling": "video",
    "simple_labeling": "video",
    "video_questions": "video_questions",
    "total_labeling": "video_questions",
    "total_labelling": "video_questions",
}
INTERNAL_LABEL_MODE = {
    "video": "simple_labelling",
    "video_questions": "total_labeling",
}
LABEL_MODE_DESCRIPTION = {
    "video": "video viewing only",
    "video_questions": "video viewing + memory questions",
}
ROI_ALIASES = {
    "cortical": "cortical",
    "hippocampal": "hippocampal",
    "hippocampus": "hippocampal",
    "hip": "hippocampal",
}
CATEGORIES_BY_N_CLASSES = {
    4: ["landscape", "sport", "room", "face"],
    5: ["map", "landscape", "sport", "face", "room"],
    6: ["map", "landscape", "sport", "face", "room", NO_TASK_LABEL],
}
ESTIMATOR_ALIASES = {
    "svc": "svc",
    "svm": "svc",
}

def load_config(path):
    with open(path, "r") as handle:
        return json.load(handle)

def resolve_path(path, base_dir=HERE):
    path = Path(path)
    if path.is_absolute():
        return path
    return (Path(base_dir) / path).resolve()

def normalize_subject(subject):
    subject = str(subject).strip()
    return subject.removeprefix("sub-")


def canonicalize_label_mode(label_mode):
    key = str(label_mode).strip().lower()
    if key not in LABEL_MODE_ALIASES:
        allowed = "video, video_questions"
        raise ValueError(f"label_mode must be one of {allowed}, got {label_mode!r}")
    return LABEL_MODE_ALIASES[key]


def canonicalize_roi(roi):
    key = str(roi).strip().lower()
    if key not in ROI_ALIASES:
        raise ValueError(f"roi must be 'cortical' or 'hippocampal', got {roi!r}")
    return ROI_ALIASES[key]


def canonicalize_estimator(estimator):
    key = str(estimator).strip().lower().replace("-", "_")
    if key not in ESTIMATOR_ALIASES:
        raise ValueError(f"estimator must be 'svc', got {estimator!r}")
    return ESTIMATOR_ALIASES[key]


def delay_tag(hrf_delay):
    delay = float(hrf_delay)
    if delay == int(delay):
        return str(int(delay))
    return str(delay).replace(".", "p")


def c_tag(svc_c):
    value = float(svc_c)
    if value == int(value):
        return str(int(value))
    return str(value).replace(".", "p")


def experiment_name(n_classes, label_mode, hrf_delay, svc_c=None, estimator="svc"):
    label_mode = canonicalize_label_mode(label_mode)
    estimator = canonicalize_estimator(estimator)
    if label_mode == "video":
        name = f"{int(n_classes)}class_delay{delay_tag(hrf_delay)}"
    else:
        name = f"{int(n_classes)}class_{label_mode}_delay{delay_tag(hrf_delay)}"
    if svc_c is not None:
        name = f"{name}_C{c_tag(svc_c)}"
    return name


def parse_experiment_name(name):
    text = str(name).strip()
    estimator = "svc"
    for suffix in ("_logreg", "_peakcentered", "_peak_centered"):
        if text.endswith(suffix):
            text = text[: -len(suffix)]
            break
    svc_c = None
    c_sep = text.rfind("_C")
    if c_sep != -1 and "_delay" in text[:c_sep]:
        svc_c = float(text[c_sep + 2 :].replace("p", "."))
        text = text[:c_sep]
    try:
        class_part, rest = text.split("class_", 1)
        n_classes = int(class_part)
        if rest.startswith("delay"):
            label_token = ""
            delay_token = rest[len("delay"):]
        else:
            label_token, delay_token = rest.rsplit("_delay", 1)
        hrf_delay = float(delay_token.replace("p", "."))
        label_mode = canonicalize_label_mode(label_token) if label_token else "video"
    except (ValueError, TypeError) as exc:
        raise ValueError(f"Cannot parse experiment name {name!r}") from exc
    return {
        "name": experiment_name(n_classes, label_mode, hrf_delay, svc_c, estimator),
        "n_classes": n_classes,
        "label_mode": label_mode,
        "hrf_delay": hrf_delay,
        "svc_c": svc_c,
        "estimator": estimator,
    }


def experiment_grid():
    """The 4/5/6-class × C grid used for the current cohort run."""
    specs = []
    for n_classes in N_CLASSES_ALLOWED:
        for svc_c in SVC_C_ALLOWED:
            specs.append(validate_experiment(n_classes, "video", 4.0, svc_c=svc_c))
    return specs


def lookup_experiment(name):
    wanted = str(name).strip()
    for spec in experiment_grid():
        if spec["name"] == wanted:
            return spec
    return parse_experiment_name(wanted)


def categories_for_n_classes(n_classes):
    n_classes = int(n_classes)
    if n_classes not in CATEGORIES_BY_N_CLASSES:
        raise ValueError(f"n_classes must be 4, 5 or 6, got {n_classes!r}")
    return list(CATEGORIES_BY_N_CLASSES[n_classes])


def validate_experiment(n_classes, label_mode, hrf_delay, svc_c=None, estimator="svc"):
    n_classes = int(n_classes)
    if n_classes not in N_CLASSES_ALLOWED:
        raise ValueError(f"n_classes must be 4, 5 or 6, got {n_classes!r}")
    label_mode = canonicalize_label_mode(label_mode)
    hrf_delay = float(hrf_delay)
    if hrf_delay not in HRF_DELAYS_S:
        raise ValueError(f"hrf_delay is in seconds and must be 0 or 4, got {hrf_delay}")
    estimator = canonicalize_estimator(estimator)
    if svc_c is not None:
        svc_c = float(svc_c)
    return {
        "name": experiment_name(n_classes, label_mode, hrf_delay, svc_c, estimator),
        "n_classes": n_classes,
        "label_mode": label_mode,
        "hrf_delay": hrf_delay,
        "svc_c": svc_c,
        "estimator": estimator,
        "categories": categories_for_n_classes(n_classes),
        "internal_label_mode": INTERNAL_LABEL_MODE[label_mode],
    }


def apply_roi_config(config, roi):
    roi = canonicalize_roi(roi)
    rois = config.get("rois") or {}
    if roi not in rois:
        raise ValueError(f"ROI {roi!r} is not defined in config['rois']")
    merged = dict(config)
    merged["roi"] = roi
    for key, value in rois[roi].items():
        merged[key] = value
    return merged


# One independent binary classifier per category (category vs all other labelled TRs).
# map has no classifier: it only appears as a negative example.
TARGET_CATEGORIES = ("face", "landscape", "sport", "room", NO_TASK_LABEL)
ALWAYS_REQUIRED_TARGETS = ("face", "landscape", "sport", "room")


def experiment_dir_name(config, spec):
    """``6class_delay4_C1`` (FD censoring on) or ``6class_delay4_C1_noFD``."""
    return spec["name"] if config.get("fd_censoring", True) else f"{spec['name']}_noFD"


def output_dir_for(config, subject, spec):
    """<output_root>/<roi>/<experiment>[_noFD]/sub-XX: one folder per ROI, experiment and subject."""
    output_root = resolve_path(config.get("output_root") or config.get("output_dir"))
    return output_root / config["roi"] / experiment_dir_name(config, spec) / f"sub-{subject}"


def model_tag(config, subject, spec):
    """``sub-06_roi-cortical_exp-6class-delay4-C1-noFD``: prefix of every file that is not a per-scan file."""
    experiment = experiment_dir_name(config, spec).replace("_", "-")
    return f"sub-{subject}_roi-{config['roi']}_exp-{experiment}"


def fd_threshold_for(config):
    return float(config["fd_threshold"]) if config.get("fd_censoring", True) else np.inf


def json_safe(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def save_run_config(path, payload):
    path.write_text(json.dumps(json_safe(payload), indent=2, sort_keys=True) + "\n")


def zoom_group_for_subject(dataset_root, subject):
    """Zoom-in / Zoom-out group from the BIDS participants.tsv, or None."""
    subject = normalize_subject(subject)
    path = resolve_path(dataset_root) / "participants.tsv" if dataset_root else None
    if path is None or not path.exists():
        print("Note: participants.tsv not found; zoom group omitted from figures")
        return None
    table = pd.read_csv(path, sep="\t", encoding="latin-1")
    if "participant_id" not in table.columns or "group" not in table.columns:
        print("Note: participants.tsv has no participant_id/group columns")
        return None
    ids = table["participant_id"].astype(str).str.strip().str.replace(r"^sub-", "", regex=True, case=False)
    hit = table.loc[ids.str.lower() == subject.lower(), "group"]
    if hit.empty or pd.isna(hit.iloc[0]):
        print(f"Note: no group in participants.tsv for sub-{subject}")
        return None
    text = str(hit.iloc[0]).strip()
    key = text.lower().replace("_", "-").replace(" ", "-")
    if key in {"zoom-in", "zoomin"}:
        return "Zoom-in"
    if key in {"zoom-out", "zoomout"}:
        return "Zoom-out"
    return text


def figure_subject_title(subject, zoom_group=None):
    title = f"sub-{subject}"
    if zoom_group:
        title = f"{title}  ·  {zoom_group}"
    return title


def print_run_banner(subject, spec, config, output_dir, zoom_group=None):
    print("=" * 72)
    print(f"subject          : sub-{subject}")
    if zoom_group:
        print(f"group            : {zoom_group}")
    print(f"roi              : {config['roi']}")
    print(f"experiment       : {spec['name']}")
    print(f"n_classes        : {spec['n_classes']}")
    print(f"categories       : {', '.join(spec['categories'])}")
    print(f"label_mode       : {spec['label_mode']} ({LABEL_MODE_DESCRIPTION[spec['label_mode']]})")
    print(f"no-task events   : rest of {NO_TASK_DURATION_S:g} s")
    print(f"HRF delay        : {spec['hrf_delay']} s")
    print(f"FD censoring     : {'FD < ' + str(config['fd_threshold']) if config.get('fd_censoring', True) else 'off (all TRs kept)'}")
    print(f"classifier       : {spec.get('estimator', 'svc')} (C={config.get('svc_C')})")
    print(f"masks            : one per scan ({config.get('mask_template')})")
    print(f"output directory : {output_dir}")
    print("=" * 72, flush=True)

def rest_sessions_for_subject(config, subject):
    """Default rest sessions, with optional per-subject overrides.

    rest_sessions is [pre, post, post_second], e.g. ["01", "01", "02"].
    rest_sessions_overrides maps subject -> the same 3-session list.
    """
    default = list(config.get("rest_sessions", ["01", "01", "02"]))
    overrides = config.get("rest_sessions_overrides", {}) or {}
    if subject in overrides:
        return [str(session) for session in overrides[subject]]
    return [str(session) for session in default]







def make_masker(mask_img, tr, smoothing_fwhm, detrend):
    masker = NiftiMasker(mask_img=mask_img,detrend=detrend,standardize=False,high_pass=None,low_pass=None,smoothing_fwhm=smoothing_fwhm,t_r=tr)
    masker.fit()
    return masker


def log(t0, msg):
    print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True)


def build_classifier(random_state, svc_C, estimator="svc"):
    canonicalize_estimator(estimator)
    clf = SVC(
        kernel="linear",
        C=svc_C,
        class_weight="balanced",
        probability=True,
        random_state=random_state,
    )
    return Pipeline([("scaler", StandardScaler()), ("svc", clf)]), "svc"

def parse_hotel_id(value):
    if pd.isna(value):
        return None
    text = str(value).strip().lower()
    if text in NO_HOTEL:
        return None
    return int(float(value))


def is_no_task_event(event, category_col="trial_type"):
    """True for events used as the 6-class no-task label: ``rest`` lasting 10 s."""
    trial_type = str(event[category_col]).strip().lower()
    if trial_type != NO_TASK_TRIAL_TYPE:
        return False
    try:
        duration = float(event["duration"])
    except (TypeError, ValueError):
        return False
    return abs(duration - NO_TASK_DURATION_S) <= NO_TASK_DURATION_TOL_S


def classify_event_row(event, categories, label_mode, qst_2_category, no_task_label=NO_TASK_LABEL, category_col="trial_type", hotel_col="hotel_id"):
    """Return (category, hotel_id) for a training event, or (None, None)."""
    if label_mode in LABEL_MODE_ALIASES:
        label_mode = INTERNAL_LABEL_MODE[canonicalize_label_mode(label_mode)]
    trial_type = str(event[category_col]).strip().lower()
    categories = list(categories)
    use_video = label_mode in {"simple_labelling", "total_labeling"}
    use_question = label_mode in {"question_labelling", "total_labeling"}
    if use_video and trial_type in categories:
        category = trial_type
    elif use_video and no_task_label in categories and is_no_task_event(event, category_col=category_col):
        category = no_task_label
    elif use_question and trial_type in qst_2_category:
        category = qst_2_category[trial_type]
    else:
        return None, None
    hotel_id = parse_hotel_id(event[hotel_col])
    if hotel_id is None:
        return None, None
    return category, hotel_id


def event_tr_mask(onset, duration, n_volumes, tr, delay=0.0):
    """Boolean mask of TRs covered by one event after HRF delay."""
    volume_times = np.arange(n_volumes) * tr
    shifted_start = float(onset) + float(delay)
    shifted_stop = float(onset) + float(duration) + float(delay)
    if shifted_stop <= shifted_start:
        return np.zeros(n_volumes, dtype=bool)
    return (volume_times >= shifted_start) & (volume_times < shifted_stop)


def create_shifted_labels_and_hotel_groups(events,n_volumes,tr,delay=4.0,label_mode="simple_labelling",categories=None,no_task_label=NO_TASK_LABEL,qst_2_category=None,
                                           category_col="trial_type",hotel_col="hotel_id"):
    """
    label_mode
    ----------
    video / simple_labelling   : video visualisation only
    video_questions / total_labeling : visualisation + memory questions
    """
    if label_mode in LABEL_MODE_ALIASES:
        label_mode = INTERNAL_LABEL_MODE[canonicalize_label_mode(label_mode)]
    categories = list(categories or categories_for_n_classes(6))
    qst_2_category = {key.lower(): value for key, value in (qst_2_category or {"memory_qst_l": "landscape", "memory_qst_s": "sport", "memory_qst_f": "face", "memory_qst_r": "room"}).items()}
    labels = np.full(n_volumes, "exclude", dtype=object)
    hotel_groups = np.full(n_volumes, -1, dtype=int)
    event_records = []

    for _, event in events.iterrows():
        category, hotel_id = classify_event_row(
            event,
            categories=categories,
            label_mode=label_mode,
            qst_2_category=qst_2_category,
            no_task_label=no_task_label,
            category_col=category_col,
            hotel_col=hotel_col,
        )
        if category is None:
            continue
        duration = float(event["duration"])
        event_mask = event_tr_mask(
            onset=event["onset"],
            duration=duration,
            n_volumes=n_volumes,
            tr=tr,
            delay=delay,
        )
        if not np.any(event_mask):
            continue
        labels[event_mask] = category
        hotel_groups[event_mask] = hotel_id
        event_records.append({
            "label": category,
            "hotel_id": int(hotel_id),
            "tr_indices": np.flatnonzero(event_mask),
        })
    category_mask = np.isin(labels, categories)
    return labels, category_mask, hotel_groups, event_records


def removed_volumes_table(n_volumes, labels, category_mask, good_motion, hotel_groups, fd=None, run=None, bold_file=None):
    """One row per TR dropped from a preprocessed BOLD (unlabeled and/or motion)."""
    labels = np.asarray(labels)
    category_mask = np.asarray(category_mask, dtype=bool)
    good_motion = np.asarray(good_motion, dtype=bool)
    hotel_groups = np.asarray(hotel_groups)
    fd = np.asarray(fd) if fd is not None else np.full(n_volumes, np.nan)
    rows = []
    for tr in range(int(n_volumes)):
        unlabeled = not bool(category_mask[tr])
        motion = not bool(good_motion[tr])
        if not unlabeled and not motion:
            continue
        if unlabeled and motion:
            reason = "unlabeled+motion"
        elif unlabeled:
            reason = "unlabeled"
        else:
            reason = "motion"
        rows.append({
            "bold_file": "" if bold_file is None else str(bold_file),
            "run": run,
            "TR": tr,
            "reason": reason,
            "label": str(labels[tr]),
            "hotel_id": int(hotel_groups[tr]),
            "framewise_displacement": float(fd[tr]),
        })
    return pd.DataFrame(rows, columns=["bold_file", "run", "TR", "reason", "label", "hotel_id", "framewise_displacement"])












def resolve_spec_from_args(args):
    if args.experiment:
        spec = lookup_experiment(args.experiment)
        if args.n_classes is not None and int(args.n_classes) != spec["n_classes"]:
            raise ValueError("--n-classes does not match --experiment")
        if args.label_mode is not None and canonicalize_label_mode(args.label_mode) != spec["label_mode"]:
            raise ValueError("--label-mode does not match --experiment")
        if args.hrf_delay is not None and float(args.hrf_delay) != spec["hrf_delay"]:
            raise ValueError("--hrf-delay does not match --experiment")
        svc_c = spec.get("svc_c")
        if args.svc_c is not None:
            if svc_c is not None and float(args.svc_c) != float(svc_c):
                raise ValueError("--svc-C does not match --experiment")
            svc_c = float(args.svc_c)
        return validate_experiment(
            spec["n_classes"], spec["label_mode"], spec["hrf_delay"], svc_c=svc_c, estimator=spec.get("estimator", "svc")
        )
    missing = [name for name, value in (
        ("--n-classes", args.n_classes),
        ("--label-mode", args.label_mode),
        ("--hrf-delay", args.hrf_delay),
    ) if value is None]
    if missing:
        raise ValueError("Provide --experiment or all of: " + ", ".join(missing))
    return validate_experiment(args.n_classes, args.label_mode, args.hrf_delay, svc_c=args.svc_c)




