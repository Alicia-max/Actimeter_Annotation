#!/usr/bin/env python3
"""Full decoding pipeline (matches run_decoder.ipynb workflow).

Steps
-----
1. Multiclass 4-way decoder (landscape / room / face / sport; map excluded)
2. Four independent one-vs-rest binary classifiers
3. Rest reactivation: apply decoders to rest run-01 (pre) vs run-02 (post)

The five classifiers (1 multiclass + 4 binary) can run in parallel
(``--parallel-classifiers``), which is the recommended HPC mode.

Example
-------
    python run_decoder.py --subject 11
    python run_decoder.py --subject 11 --mask anatomical_hippocampus
    # HPC-friendly (5 classifiers x 4 CV workers = 20 cores):
    python run_decoder.py --subject 11 --parallel-classifiers 5 \\
        --n-jobs-per-classifier 4 --skip-html
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
from bids import BIDSLayout
from joblib import Parallel, delayed
from nilearn.decoding import Decoder
from nilearn.image import concat_imgs, index_img
from nilearn.masking import compute_multi_epi_mask
from nilearn.plotting import plot_stat_map, view_img
from scipy.special import softmax
from sklearn.model_selection import LeaveOneGroupOut

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

ALL_EVENT_CATEGORIES = {"map", "landscape", "room", "face", "sport"}
DECODE_CATEGORIES = ("landscape", "room", "face", "sport")  # no map

QUESTION_TO_CATEGORY = {
    "memory_qst_l": "landscape",
    "memory_qst_s": "sport",
    "memory_qst_f": "face",
    "memory_qst_r": "room",
}
LABEL_MODES = ("video", "question", "both")

HIGH_PASS = 1 / 128
TR = 1.5
SMOOTHING_FWHM = 4.0

CONFOUND_COLS = [
    "trans_x",
    "trans_y",
    "trans_z",
    "rot_x",
    "rot_y",
    "rot_z",
    "csf",
    "white_matter",
]

MASK_FILES = {
    "anatomical_cortex": "anatomical_cortical_mask.nii.gz",
    "anatomical_hippocampus": "anatomical_hippocampus_mask.nii.gz",
    "functional_anatomical_cortex": "func_and_anat_cortical_mask.nii.gz",
    "whole_brain": None,
}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args():
    p = argparse.ArgumentParser(
        description="Multiclass + binary decoding + rest pre/post reactivation"
    )
    p.add_argument("--subject", type=str, required=True)
    p.add_argument("--session", type=str, default="01")
    p.add_argument("--task", type=str, default="video")
    p.add_argument("--runs", type=str, nargs="+", default=["02", "03"])
    p.add_argument(
        "--layout",
        type=str,
        default="../derivatives/bids",
        help="Cached BIDSLayout path (relative to this script by default)",
    )
    p.add_argument(
        "--mask",
        type=str,
        default="anatomical_cortex",
        choices=list(MASK_FILES),
    )
    p.add_argument(
        "--label-mode",
        type=str,
        default="video",
        choices=LABEL_MODES,
        help="Which events to label: video viewing, memory questions, or both",
    )
    p.add_argument(
        "--cv-groups",
        type=str,
        default="hotel",
        choices=("hotel", "run"),
        help="Leave-one-out grouping: hotel (LOHO) or run (LORO)",
    )
    p.add_argument("--delay", type=float, default=4.0)
    p.add_argument("--tr", type=float, default=TR)
    p.add_argument("--fd-thresh", type=float, default=0.5)
    p.add_argument(
        "--estimator",
        type=str,
        default="svc_l2",
        help="nilearn Decoder estimator (e.g. svc, svc_l2)",
    )
    p.add_argument("--screening-percentile", type=float, default=80.0)
    p.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Default: <project>/derivatives/decoding/sub-<id>/run_decoder",
    )
    p.add_argument(
        "--bg-img",
        type=str,
        default=None,
        help="T1w underlay (default: try ses-02 anat)",
    )
    p.add_argument("--rest-pre", type=str, default="01", help="Pre-learning rest run")
    p.add_argument("--rest-post", type=str, default="02", help="Post-learning rest run")
    p.add_argument("--skip-multiclass", action="store_true")
    p.add_argument("--skip-binary", action="store_true")
    p.add_argument("--skip-rest", action="store_true")
    p.add_argument(
        "--skip-html",
        action="store_true",
        help="Skip interactive HTML views (faster / safer on HPC)",
    )
    p.add_argument(
        "--parallel-classifiers",
        type=int,
        default=1,
        help=(
            "Outer parallelism across the 5 classifiers (1 multiclass + 4 binary). "
            "Use 5 on HPC. Keep n_jobs_per_classifier modest to avoid oversubscription "
            "(e.g. 5 x 4 = 20 cores)."
        ),
    )
    p.add_argument(
        "--n-jobs-per-classifier",
        type=int,
        default=None,
        help=(
            "Inner Decoder CV workers per classifier. "
            "Default: -1 if parallel-classifiers==1, else 1."
        ),
    )
    p.add_argument(
        "--n-jobs",
        type=int,
        default=None,
        help="Deprecated alias for --n-jobs-per-classifier",
    )
    p.add_argument("--verbose", type=int, default=1)
    return p.parse_args()


def resolve_n_jobs(args) -> int:
    """Inner Decoder workers; avoid nested oversubscription when outer parallel > 1."""
    if args.n_jobs_per_classifier is not None:
        return args.n_jobs_per_classifier
    if args.n_jobs is not None:
        return args.n_jobs
    return -1 if args.parallel_classifiers <= 1 else 1


def resolve_paths(args):
    code_dir = Path(__file__).resolve().parent
    project_dir = code_dir.parent

    layout_path = Path(args.layout)
    if not layout_path.is_absolute():
        layout_path = (code_dir / layout_path).resolve()

    masks_dir = project_dir / "derivatives" / "masks" / f"sub-{args.subject}"
    output_dir = (
        Path(args.output_dir)
        if args.output_dir
        else project_dir
        / "derivatives"
        / "decoding"
        / f"sub-{args.subject}"
        / "run_decoder"
    )
    return code_dir, project_dir, layout_path, masks_dir, output_dir


# ---------------------------------------------------------------------------
# Labeling / data loading
# ---------------------------------------------------------------------------


def create_shifted_labels_and_hotel_groups(
    events: pd.DataFrame,
    n_volumes: int,
    tr: float,
    delay: float = 4.0,
    label_mode: str = "video",
):
    """HRF-shifted per-volume labels; non-selected events stay 'exclude'."""
    if label_mode not in LABEL_MODES:
        raise ValueError(f"label_mode must be one of {LABEL_MODES}, got {label_mode!r}")

    use_video = label_mode in {"video", "both"}
    use_question = label_mode in {"question", "both"}

    labels = np.full(n_volumes, "exclude", dtype=object)
    hotel_groups = np.full(n_volumes, -1, dtype=int)
    volume_times = np.arange(n_volumes) * tr

    for _, event in events.iterrows():
        trial_type = str(event["trial_type"]).strip().lower()

        if use_video and trial_type in ALL_EVENT_CATEGORIES:
            category = trial_type
        elif use_question and trial_type in QUESTION_TO_CATEGORY:
            category = QUESTION_TO_CATEGORY[trial_type]
        else:
            continue

        hotel_raw = event["hotel_id"]
        if pd.isna(hotel_raw) or str(hotel_raw).strip().lower() in {"n/a", "nan", ""}:
            continue
        hotel_id = int(float(hotel_raw))

        onset = float(event["onset"])
        duration = float(event["duration"])
        shifted_start = onset + delay
        shifted_stop = onset + duration + delay
        event_mask = (volume_times >= shifted_start) & (volume_times < shifted_stop)

        labels[event_mask] = category
        hotel_groups[event_mask] = hotel_id

    category_mask = np.isin(labels, list(ALL_EVENT_CATEGORIES))
    return labels, category_mask, hotel_groups


def load_video_data(layout, args):
    """Load video runs; return bold, masks, multiclass labels, binary labels, groups."""
    bold_imgs = []
    sample_masks = []
    y_multiclass = []
    y_binary = {c: [] for c in DECODE_CATEGORIES}
    hotel_groups = []
    run_groups = []

    for run in args.runs:
        events = pd.read_csv(
            layout.get(
                subject=args.subject,
                session=args.session,
                task=args.task,
                run=run,
                suffix="events",
                extension="tsv",
            )[0].path,
            sep="\t",
        )
        bold_img = nib.load(
            layout.get(
                subject=args.subject,
                session=args.session,
                task=args.task,
                run=run,
                suffix="bold",
                extension="nii.gz",
                desc="preproc",
                space="T1w",
            )[0].path
        )
        confounds = pd.read_csv(
            layout.get(
                subject=args.subject,
                session=args.session,
                task=args.task,
                run=run,
                desc="confounds",
                extension="tsv",
            )[0].path,
            sep="\t",
        )
        good_motion = confounds["framewise_displacement"].fillna(0) < args.fd_thresh
        n_volumes = bold_img.shape[-1]

        labels, category_mask, hotels = create_shifted_labels_and_hotel_groups(
            events=events,
            n_volumes=n_volumes,
            tr=args.tr,
            delay=args.delay,
            label_mode=args.label_mode,
        )
        # Keep content categories only (drop map + exclude + high motion)
        content_mask = good_motion.to_numpy() & np.isin(labels, list(DECODE_CATEGORIES))
        clean_labels = labels[content_mask]

        bold_imgs.append(bold_img)
        sample_masks.append(content_mask)
        y_multiclass.append(clean_labels)
        hotel_groups.append(hotels[content_mask])
        run_groups.append(np.full(content_mask.sum(), int(run), dtype=int))

        for category in DECODE_CATEGORIES:
            y_binary[category].append(
                np.where(clean_labels == category, category, "others")
            )

    return bold_imgs, sample_masks, y_multiclass, y_binary, hotel_groups, run_groups


def resolve_mask(args, masks_dir: Path, bold_imgs):
    if args.mask == "whole_brain":
        return compute_multi_epi_mask(bold_imgs)
    path = masks_dir / MASK_FILES[args.mask]
    if not path.exists():
        raise FileNotFoundError(path)
    return nib.load(path)


def resolve_bg_img(args, project_dir: Path):
    if args.bg_img:
        return nib.load(args.bg_img)
    default = (
        project_dir
        / f"sub-{args.subject}"
        / "ses-02"
        / "anat"
        / f"sub-{args.subject}_ses-02_T1w.nii.gz"
    )
    return nib.load(default) if default.exists() else None


def build_xy(bold_imgs, sample_masks, y_runs, group_runs):
    """Concatenate cleaned volumes + labels + CV groups."""
    X_img = concat_imgs(bold_imgs)
    keep = np.concatenate(sample_masks)
    y = np.concatenate(y_runs)
    groups = np.concatenate(group_runs)
    # sample_masks already select the volumes that match y/groups
    kept_idx = np.where(keep)[0]
    X_clean = index_img(X_img, kept_idx)
    assert X_clean.shape[-1] == len(y) == len(groups)
    return X_clean, y, groups


def make_decoder(args, mask_img, n_jobs: int):
    return Decoder(
        estimator=args.estimator,
        mask=mask_img,
        cv=LeaveOneGroupOut(),
        screening_percentile=args.screening_percentile,
        high_pass=HIGH_PASS,
        smoothing_fwhm=SMOOTHING_FWHM,
        scoring="balanced_accuracy",
        standardize=True,
        n_jobs=n_jobs,
        t_r=args.tr,
        verbose=args.verbose,
    )


def save_coef_maps(decoder, output_dir: Path, tag: str, bg_img=None, skip_html=False):
    output_dir.mkdir(parents=True, exist_ok=True)
    for category, coef_img in decoder.coef_img_.items():
        if category == "others":
            continue
        stem = output_dir / f"coef_{tag}_{category}"
        coef_img.to_filename(str(stem.with_suffix(".nii.gz")))

        if bg_img is not None:
            if not skip_html:
                html_view = view_img(
                    coef_img,
                    bg_img=bg_img,
                    title=f"{tag}: {category}",
                    dim=-1,
                )
                html_view.save_as_html(str(stem.with_suffix(".html")))

            display = plot_stat_map(
                coef_img,
                bg_img=bg_img,
                title=f"{tag}: {category}",
                display_mode="ortho",
                colorbar=True,
            )
            display.savefig(str(stem.with_suffix(".png")))
            display.close()
            plt.close("all")
        print(f"  saved {stem.name}.*", flush=True)


def cv_scores_to_df(decoder, tag: str) -> pd.DataFrame:
    rows = []
    for label, scores in decoder.cv_scores_.items():
        for fold, score in enumerate(scores, start=1):
            rows.append(
                {
                    "tag": tag,
                    "label": label,
                    "fold": fold,
                    "balanced_accuracy": float(score),
                }
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Classifier fits (multiclass + 4 binary), optionally in parallel
# ---------------------------------------------------------------------------


def _fit_one_classifier(
    kind: str,
    category: str | None,
    X,
    y_multi,
    groups,
    mask_img,
    estimator: str,
    screening_percentile: float,
    tr: float,
    n_jobs: int,
    verbose: int,
    out_dir: str,
    bg_img_path: str | None,
    skip_html: bool,
    cv_groups_name: str,
):
    """Fit one decoder (worker-safe). Returns (kind, category, decoder, cv_df)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    if kind == "multiclass":
        y = y_multi
        tag = "multiclass"
        print(f"[fit] multiclass | n={len(y)} | {Counter(y)}", flush=True)
    else:
        y = np.where(y_multi == category, category, "others")
        tag = f"binary_{category}"
        print(f"[fit] {tag} | n={len(y)} | {Counter(y)}", flush=True)

    decoder = Decoder(
        estimator=estimator,
        mask=mask_img,
        cv=LeaveOneGroupOut(),
        screening_percentile=screening_percentile,
        high_pass=HIGH_PASS,
        smoothing_fwhm=SMOOTHING_FWHM,
        scoring="balanced_accuracy",
        standardize=True,
        n_jobs=n_jobs,
        t_r=tr,
        verbose=verbose,
    )
    decoder.fit(X, y, groups=groups)

    for label, scores in decoder.cv_scores_.items():
        print(
            f"  [{tag}] {label:12s}: {np.round(scores, 3)}, mean={np.mean(scores):.3f}",
            flush=True,
        )

    cv_df = cv_scores_to_df(decoder, tag)
    cv_df.to_csv(out / "cv_scores.csv", index=False)

    bg_img = nib.load(bg_img_path) if bg_img_path else None
    save_coef_maps(decoder, out, tag=tag, bg_img=bg_img, skip_html=skip_html)

    joblib.dump(decoder, out / "decoder.joblib")

    meta = {
        "step": kind,
        "category": category,
        "classes": [str(c) for c in decoder.classes_],
        "n_samples": int(len(y)),
        "cv_groups": cv_groups_name,
        "mean_cv_balanced_accuracy": {
            str(k): float(np.mean(v)) for k, v in decoder.cv_scores_.items()
        },
    }
    with open(out / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    return kind, category, decoder, cv_df


def run_classifiers_parallel(X, y_multi, groups, args, mask_img, output_dir: Path, bg_img):
    """Run multiclass + binary fits, optionally in parallel across classifiers."""
    n_jobs_inner = resolve_n_jobs(args)
    tasks = []

    if not args.skip_multiclass:
        tasks.append(
            (
                "multiclass",
                None,
                str(output_dir / "multiclass"),
            )
        )
    if not args.skip_binary:
        for category in DECODE_CATEGORIES:
            tasks.append(
                (
                    "binary",
                    category,
                    str(output_dir / "binary" / category),
                )
            )

    if not tasks:
        return None, {}

    n_outer = min(max(1, args.parallel_classifiers), len(tasks))
    total_workers_hint = (
        n_outer * (os.cpu_count() or 1)
        if n_jobs_inner == -1
        else n_outer * max(1, n_jobs_inner)
    )
    print("\n" + "=" * 60)
    print(
        f"STEPS 1–2: Fitting {len(tasks)} classifier(s) "
        f"(outer={n_outer}, inner n_jobs={n_jobs_inner}; "
        f"~{total_workers_hint} threads if fully used)"
    )
    print("=" * 60)
    print(f"Samples: {len(y_multi)} | {Counter(y_multi)}")
    print(f"CV groups ({args.cv_groups}): {len(np.unique(groups))} unique")

    bg_img_path = None
    if bg_img is not None:
        # Persist underlay once so workers can reload (pickling Niimg is heavy)
        bg_path = output_dir / "_bg_img.nii.gz"
        if not bg_path.exists():
            bg_img.to_filename(str(bg_path))
        bg_img_path = str(bg_path)

    common = dict(
        X=X,
        y_multi=y_multi,
        groups=groups,
        mask_img=mask_img,
        estimator=args.estimator,
        screening_percentile=args.screening_percentile,
        tr=args.tr,
        n_jobs=n_jobs_inner,
        verbose=args.verbose,
        bg_img_path=bg_img_path,
        skip_html=args.skip_html,
        cv_groups_name=args.cv_groups,
    )

    results = Parallel(n_jobs=n_outer, verbose=10)(
        delayed(_fit_one_classifier)(
            kind=kind,
            category=category,
            out_dir=out_dir,
            **common,
        )
        for kind, category, out_dir in tasks
    )

    multiclass_decoder = None
    binary_decoders = {}
    all_cv = []
    for kind, category, decoder, cv_df in results:
        all_cv.append(cv_df)
        if kind == "multiclass":
            multiclass_decoder = decoder
        else:
            binary_decoders[category] = decoder

    if all_cv:
        pd.concat(all_cv, ignore_index=True).to_csv(
            output_dir / "all_cv_scores.csv", index=False
        )
    if binary_decoders:
        bin_dir = output_dir / "binary"
        bin_dir.mkdir(parents=True, exist_ok=True)
        bin_cvs = [cv for cv in all_cv if str(cv["tag"].iloc[0]).startswith("binary_")]
        if bin_cvs:
            pd.concat(bin_cvs, ignore_index=True).to_csv(
                bin_dir / "cv_scores.csv", index=False
            )

    return multiclass_decoder, binary_decoders


# ---------------------------------------------------------------------------
# Step 3 — rest reactivation (pre vs post)
# ---------------------------------------------------------------------------


def load_rest(layout, args, run_id: str):
    bold = layout.get(
        subject=args.subject,
        session=args.session,
        task="rest",
        run=run_id,
        suffix="bold",
        extension="nii.gz",
        desc="preproc",
        space="T1w",
    )[0]
    conf = layout.get(
        subject=args.subject,
        session=args.session,
        task="rest",
        run=run_id,
        desc="confounds",
        extension="tsv",
    )[0]
    img = nib.load(bold.path)
    confounds = pd.read_csv(conf.path, sep="\t")[CONFOUND_COLS].bfill().ffill()
    return img, confounds


def score_rest_multiclass(decoder, img, confounds, tr: float) -> pd.DataFrame:
    classes = list(decoder.classes_)
    try:
        X = decoder.masker_.transform(img, confounds=confounds)
    except TypeError:
        # older nilearn / masker path without confounds kw
        X = decoder.masker_.transform(img)
    scores = np.asarray(decoder.decision_function(X))
    if scores.ndim == 1:
        scores = scores[:, None]
    proba = softmax(scores, axis=1)
    pred = np.asarray(classes)[scores.argmax(axis=1)]

    df = pd.DataFrame(proba, columns=classes)
    df.insert(0, "TR", np.arange(len(df)))
    df.insert(1, "time_seconds", np.arange(len(df)) * tr)
    df["predicted_category"] = pred
    return df


def score_rest_binary(decoders: dict, img, confounds, tr: float) -> pd.DataFrame:
    """Per-category evidence = decision score for the positive class."""
    frames = {"TR": None, "time_seconds": None}
    for category, decoder in decoders.items():
        try:
            X = decoder.masker_.transform(img, confounds=confounds)
        except TypeError:
            X = decoder.masker_.transform(img)
        scores = np.asarray(decoder.decision_function(X)).ravel()
        # Binary Decoder: score > 0 predicts classes_[1]. Flip so higher = category.
        classes = list(decoder.classes_)
        if len(classes) == 2 and classes[1] != category:
            scores = -scores
        frames[category] = scores
        if frames["TR"] is None:
            frames["TR"] = np.arange(len(scores))
            frames["time_seconds"] = frames["TR"] * tr
    return pd.DataFrame(frames)


def summarize_multiclass_rest(pre_df, post_df, classes) -> pd.DataFrame:
    rows = []
    for name, df in [("pre", pre_df), ("post", post_df)]:
        row = {"rest": name, "n_volumes": len(df)}
        for c in classes:
            row[f"mean_p_{c}"] = float(df[c].mean())
            row[f"pct_pred_{c}"] = float(100.0 * (df["predicted_category"] == c).mean())
        row["pct_max_p_gt_0.4"] = float(
            100.0 * (df[list(classes)].max(axis=1) > 0.4).mean()
        )
        rows.append(row)

    summary = pd.DataFrame(rows)
    # delta row
    delta = {"rest": "delta_post_minus_pre", "n_volumes": np.nan}
    for c in classes:
        delta[f"mean_p_{c}"] = (
            summary.loc[summary.rest == "post", f"mean_p_{c}"].iloc[0]
            - summary.loc[summary.rest == "pre", f"mean_p_{c}"].iloc[0]
        )
        delta[f"pct_pred_{c}"] = (
            summary.loc[summary.rest == "post", f"pct_pred_{c}"].iloc[0]
            - summary.loc[summary.rest == "pre", f"pct_pred_{c}"].iloc[0]
        )
    delta["pct_max_p_gt_0.4"] = (
        summary.loc[summary.rest == "post", "pct_max_p_gt_0.4"].iloc[0]
        - summary.loc[summary.rest == "pre", "pct_max_p_gt_0.4"].iloc[0]
    )
    return pd.concat([summary, pd.DataFrame([delta])], ignore_index=True)


def plot_rest_multiclass(pre_df, post_df, classes, subject, out_dir: Path):
    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharey=True)
    for ax, df, title in zip(
        axes,
        [pre_df, post_df],
        ["Pre-learning rest (run-01)", "Post-learning rest (run-02)"],
    ):
        df.set_index("time_seconds")[list(classes)].plot(
            ax=ax, linewidth=1, legend=(ax is axes[0])
        )
        ax.set_ylabel("P(class | volume)")
        ax.set_title(title)
    axes[-1].set_xlabel("Time (seconds)")
    plt.tight_layout()
    fig.savefig(out_dir / "rest_pre_vs_post_timecourse.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(classes))
    w = 0.35
    ax.bar(x - w / 2, [pre_df[c].mean() for c in classes], w, label="pre (run-01)")
    ax.bar(x + w / 2, [post_df[c].mean() for c in classes], w, label="post (run-02)")
    ax.set_xticks(x)
    ax.set_xticklabels(classes)
    ax.set_ylabel("Mean P(class)")
    ax.set_title(f"sub-{subject}: multiclass rest evidence (pre vs post)")
    ax.legend()
    plt.tight_layout()
    fig.savefig(out_dir / "rest_pre_vs_post_bars.png", dpi=150)
    plt.close(fig)


def plot_rest_binary(pre_df, post_df, classes, subject, out_dir: Path):
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(classes))
    w = 0.35
    ax.bar(x - w / 2, [pre_df[c].mean() for c in classes], w, label="pre (run-01)")
    ax.bar(x + w / 2, [post_df[c].mean() for c in classes], w, label="post (run-02)")
    ax.axhline(0, color="k", linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(classes)
    ax.set_ylabel("Mean decision score (category vs others)")
    ax.set_title(f"sub-{subject}: binary rest evidence (pre vs post)")
    ax.legend()
    plt.tight_layout()
    fig.savefig(out_dir / "rest_binary_pre_vs_post_bars.png", dpi=150)
    plt.close(fig)


def run_rest_reactivation(
    layout,
    args,
    multiclass_decoder,
    binary_decoders,
    output_dir: Path,
):
    print("\n" + "=" * 60)
    print("STEP 3: Rest reactivation (pre run-01 vs post run-02)")
    print("=" * 60)

    out = output_dir / "rest_reactivation"
    out.mkdir(parents=True, exist_ok=True)

    pre_img, pre_conf = load_rest(layout, args, args.rest_pre)
    post_img, post_conf = load_rest(layout, args, args.rest_post)

    # --- multiclass ---
    if multiclass_decoder is not None:
        pre_df = score_rest_multiclass(
            multiclass_decoder, pre_img, pre_conf, args.tr
        )
        post_df = score_rest_multiclass(
            multiclass_decoder, post_img, post_conf, args.tr
        )
        pre_df.insert(0, "rest", "pre")
        post_df.insert(0, "rest", "post")
        classes = list(multiclass_decoder.classes_)

        summary = summarize_multiclass_rest(pre_df, post_df, classes)
        print("\nMulticlass pre vs post:")
        print(summary.to_string(index=False))

        pre_df.to_csv(out / f"multiclass_rest_pre_run-{args.rest_pre}_proba.csv", index=False)
        post_df.to_csv(
            out / f"multiclass_rest_post_run-{args.rest_post}_proba.csv", index=False
        )
        summary.to_csv(out / "multiclass_rest_pre_vs_post_summary.csv", index=False)
        plot_rest_multiclass(pre_df, post_df, classes, args.subject, out)

    # --- binary ---
    if binary_decoders:
        pre_bin = score_rest_binary(binary_decoders, pre_img, pre_conf, args.tr)
        post_bin = score_rest_binary(binary_decoders, post_img, post_conf, args.tr)
        pre_bin.insert(0, "rest", "pre")
        post_bin.insert(0, "rest", "post")

        rows = []
        for name, df in [("pre", pre_bin), ("post", post_bin)]:
            row = {"rest": name, "n_volumes": len(df)}
            for c in DECODE_CATEGORIES:
                row[f"mean_score_{c}"] = float(df[c].mean())
            rows.append(row)
        delta = {"rest": "delta_post_minus_pre", "n_volumes": np.nan}
        for c in DECODE_CATEGORIES:
            delta[f"mean_score_{c}"] = rows[1][f"mean_score_{c}"] - rows[0][f"mean_score_{c}"]
        bin_summary = pd.DataFrame(rows + [delta])
        print("\nBinary pre vs post (mean decision scores):")
        print(bin_summary.to_string(index=False))

        pre_bin.to_csv(
            out / f"binary_rest_pre_run-{args.rest_pre}_scores.csv", index=False
        )
        post_bin.to_csv(
            out / f"binary_rest_post_run-{args.rest_post}_scores.csv", index=False
        )
        bin_summary.to_csv(out / "binary_rest_pre_vs_post_summary.csv", index=False)
        plot_rest_binary(pre_bin, post_bin, DECODE_CATEGORIES, args.subject, out)

    print(f"\nRest outputs -> {out}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    args = parse_args()
    _, project_dir, layout_path, masks_dir, output_dir = resolve_paths(args)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"Subject {args.subject} | mask={args.mask} | label_mode={args.label_mode} | "
        f"cv_groups={args.cv_groups}"
    )
    print(f"Output: {output_dir}")

    layout = BIDSLayout.load(str(layout_path))

    bold_imgs, sample_masks, y_multi_runs, y_binary, hotel_groups, run_groups = (
        load_video_data(layout, args)
    )
    group_runs = hotel_groups if args.cv_groups == "hotel" else run_groups

    mask_img = resolve_mask(args, masks_dir, bold_imgs)
    bg_img = resolve_bg_img(args, project_dir)

    X, y_multi, groups = build_xy(bold_imgs, sample_masks, y_multi_runs, group_runs)

    meta = {
        "subject": args.subject,
        "session": args.session,
        "task": args.task,
        "runs": args.runs,
        "mask": args.mask,
        "label_mode": args.label_mode,
        "cv_groups": args.cv_groups,
        "delay": args.delay,
        "tr": args.tr,
        "fd_thresh": args.fd_thresh,
        "estimator": args.estimator,
        "n_samples": int(len(y_multi)),
        "class_counts": {k: int(v) for k, v in Counter(y_multi).items()},
        "rest_pre": args.rest_pre,
        "rest_post": args.rest_post,
        "parallel_classifiers": args.parallel_classifiers,
        "n_jobs_per_classifier": resolve_n_jobs(args),
        "skip_html": args.skip_html,
    }
    with open(output_dir / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    multiclass_decoder, binary_decoders = run_classifiers_parallel(
        X, y_multi, groups, args, mask_img, output_dir, bg_img
    )

    if not args.skip_rest:
        if multiclass_decoder is None and not binary_decoders:
            raise RuntimeError(
                "Rest step needs at least one fitted decoder "
                "(do not skip both multiclass and binary)."
            )
        run_rest_reactivation(
            layout, args, multiclass_decoder, binary_decoders, output_dir
        )

    print(f"\nDone. All outputs in: {output_dir}")


if __name__ == "__main__":
    main()
