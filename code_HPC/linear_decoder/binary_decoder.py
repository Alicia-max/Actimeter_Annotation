#!/usr/bin/env python
"""
One-vs-rest decoders: one independent linear SVC per category (face, landscape, sport,
room, no-task), trained on the video scans, evaluated with leave-one-hotel-out
cross-validation, then applied to the other fMRI scans of the subject.

    python binary_decoder.py --subject 06 --roi cortical --experiment 6class_delay4_C1
    python binary_decoder.py --subject 06 --roi hippocampal --experiment 6class_delay4_C1

The cortical and hippocampal decoders are fully independent: each has its own masks,
voxels, classifiers and output folder.

Pipeline (see scans.py, evaluation.py, decoding.py, figures.py):

  1. read the video scans with their own ROI masks; decoder voxels = voxels shared by those masks
  2. label the TRs from the events (HRF-shifted), extract smoothed / detrended / motion-
     regressed signals
  3. leave-one-hotel-out CV (scaler and classifier refitted inside every fold) -> evaluation/
  4. final classifiers fitted on all training TRs -> classifiers/, maps/
  5. training inputs X, y and metadata -> pck/
  6. decode rest / memoryT / memoryP / localiser / memory questions -> decoding/, figures/

    python binary_decoder.py ... --decode-only                       # step 6 only, with the saved classifiers
    python binary_decoder.py ... --decode-only --tasks rest memoryT  # a subset of the scans
    python binary_decoder.py ... --skip-decoding                     # steps 1-5 only
    python binary_decoder.py ... --maps-only                         # rewrite the weight maps

Output folder: ``<output_root>/<roi>/<experiment>[_noFD]/sub-XX/`` with

    classifiers/   <tag>_category-<c>_classifier.joblib      compact fitted classifier (models.py)
    evaluation/    <tag>_metrics_*.csv, confusion matrices, held-out predictions, training tables
    figures/       <task>/*.png                              time series and heatmaps
    maps/          <tag>_category-<c>_weights.nii.gz         voxel weights (standardised space)
                   <tag>_desc-decodervoxels_mask.nii.gz      the voxels of every decoder
    decoding/      <task>/<scan>_probabilities.csv, _decision_function.csv, decoding_status.csv
    pck/           <tag>_training-data.pck                   X, y, groups and voxel metadata
    run_config.json

``<tag>`` = ``sub-XX_roi-<roi>_exp-<experiment>``, e.g. ``sub-06_roi-cortical_exp-6class-delay4-C1-noFD``.

Existing results are never overwritten unless ``--overwrite`` is given: a finished
training with identical inputs and settings is reused, one with different inputs stops
with an explanation. FD censoring is off by default (``--fd-censoring`` to enable it).
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from argparse import ArgumentParser
from pathlib import Path

import joblib
import nibabel as nib
import numpy as np
import pandas as pd
import sklearn

import decoder as dec
import decoding
import evaluation as ev
import models
import scans as sc

HERE = Path(__file__).resolve().parent
FORMAT_VERSION = 2


# ---------------------------------------------------------------- paths

def layout(config, subject, spec):
    """Every output location of one (roi, experiment, subject)."""
    root = dec.output_dir_for(config, subject, spec)
    tag = dec.model_tag(config, subject, spec)
    return {
        "root": root,
        "tag": tag,
        "classifiers": root / "classifiers",
        "evaluation": root / "evaluation",
        "figures": root / "figures",
        "maps": root / "maps",
        "decoding": root / "decoding",
        "pck": root / "pck",
        "run_config": root / "run_config.json",
        "feature_mask": decoding.feature_mask_path(root, tag),
        "pck_file": root / "pck" / f"{tag}_training-data.pck",
        "weights": lambda target: root / "maps" / f"{tag}_category-{target}_weights.nii.gz",
    }


def classifier_params(config, spec):
    return {
        "estimator": "SVC(kernel='linear', class_weight='balanced', probability=True)",
        "C": float(spec["svc_c"] if spec.get("svc_c") is not None else config.get("svc_C", 1.0)),
        "random_state": int(config.get("random_state", 4)),
        "scaler": "StandardScaler (fitted on the training TRs only)",
    }


def file_fingerprint(path):
    path = Path(path)
    if not path.exists():
        return None
    stat = path.stat()
    return {"path": str(path), "size": stat.st_size, "mtime": int(stat.st_mtime)}


def training_signature(config, spec, scans_):
    """Hash of everything that determines the trained decoder: settings, input files (size, mtime)."""
    payload = {
        "format": FORMAT_VERSION,
        "roi": config["roi"],
        "experiment": spec["name"],
        "categories": spec["categories"],
        "hrf_delay": spec["hrf_delay"],
        "label_mode": spec["label_mode"],
        "classifier": classifier_params(config, spec),
        "tr": float(config["tr"]),
        "smoothing_fwhm": float(config["smoothing_fwhm"]),
        "detrend": bool(config.get("detrend", True)),
        "fd_censoring": bool(config.get("fd_censoring", True)),
        "fd_threshold": float(config["fd_threshold"]) if config.get("fd_censoring", True) else None,
        "scans": [
            {"name": scan.name, "bold": file_fingerprint(scan.bold_path), "motion": file_fingerprint(scan.motion_path),
             "events": file_fingerprint(scan.events_path), "acquisition": scan.acquisition,
             "mask_sources": [file_fingerprint(path) for path in scan.mask_sources]}
            for scan in scans_
        ],
    }
    digest = hashlib.sha1(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    return digest, payload


# ---------------------------------------------------------------- training pieces

def fit_final_classifiers(X, y, pipeline, targets):
    """Fit every category classifier on ALL training TRs, then keep its compact form (checked against sklearn)."""
    from sklearn.base import clone

    classifiers = {}
    for target in targets:
        fitted = clone(pipeline).fit(X, ev.to_binary(y, target))
        classifiers[target] = models.compact_pipeline(fitted, X_check=X)
    return classifiers


def positive_proba(classifier, X):
    return classifier.predict_proba(X)[:, list(classifier.classes_).index(ev.POSITIVE)]


def save_weight_maps(classifiers, masker, paths):
    """One signed NIfTI per category, on the voxel grid of the decoder; weights are in standardised feature space."""
    saved = []
    for target, classifier in classifiers.items():
        image = masker.inverse_transform(classifier.coef_.astype(np.float32))
        path = paths["weights"](target)
        path.parent.mkdir(parents=True, exist_ok=True)
        image.to_filename(str(path))
        saved.append(path)
    print(f"Saved {len(saved)} weight maps to {paths['maps']}")
    return saved


def save_training_data(paths, config, spec, subject, data, X, y, groups, run_ids, scan_names, kept_tr, fd, targets):
    """X, y and everything needed to rebuild the decoder inputs, in one gzip-compressed pickle."""
    mask = np.asarray(data["feature_mask"].dataobj) > 0
    tr = float(config["tr"])
    payload = {
        "format_version": FORMAT_VERSION,
        "subject": f"sub-{subject}",
        "roi": config["roi"],
        "experiment": spec,
        "model_tag": paths["tag"],
        "X": X,
        "y": np.asarray(y).astype(str),
        "hotel_id": np.asarray(groups),
        "run": np.asarray(run_ids),
        "scan": np.asarray(scan_names).astype(str),
        "TR": np.asarray(kept_tr, dtype=int),
        "time": np.asarray(kept_tr) * tr,
        "framewise_displacement": np.asarray(fd),
        "voxel_ijk": np.argwhere(mask).astype(np.int16),   # voxel of each column of X
        "affine": data["feature_mask"].affine,
        "mask_shape": mask.shape,
        "feature_mask_file": paths["feature_mask"].name,
        "targets": list(targets),
        "categories": list(spec["categories"]),
        "scans": [scan.name for scan in data["scans"]],
        "scan_masks": [str(scan.mask_path) for scan in data["scans"]],
        "preprocessing": {
            "bold": [str(scan.bold_path) for scan in data["scans"]],
            "smoothing_fwhm": float(config["smoothing_fwhm"]),
            "detrend": bool(config.get("detrend", True)),
            "confounds": "6 SPM realignment parameters (rp_*.txt)",
            "tr": tr,
            "hrf_delay_seconds": float(spec["hrf_delay"]),
            "fd_threshold": float(config["fd_threshold"]) if config.get("fd_censoring", True) else None,
            "standardisation": "none here; StandardScaler is part of each classifier",
        },
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "how_to_load": "joblib.load(path)  # gzip-compressed pickle; X is (n_TRs, n_voxels), voxel_ijk gives each column's voxel",
    }
    path = paths["pck_file"]
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(payload, path, compress=("gzip", 3))
    print(f"Saved training data {path.name} ({path.stat().st_size / 1e6:.1f} MB for X {X.shape} {X.dtype})")
    return path


def training_samples_table(y, groups, run_ids, scan_names):
    frame = pd.DataFrame({"scan": scan_names, "run": run_ids, "hotel_id": groups, "label": y})
    return frame.groupby(["scan", "run", "hotel_id", "label"], sort=True).size().rename("n_TRs").reset_index()


def write_run_config(paths, status, **extra):
    dec.save_run_config(paths["run_config"], {"training_status": status, "format_version": FORMAT_VERSION, **extra})


# ---------------------------------------------------------------- pipelines

def run_training(subject, config, overwrite=False, save_pck=True):
    """Steps 1-5. Returns (paths, classifiers, feature_mask_img, reused)."""
    t0 = time.time()
    spec = config["_experiment"]
    candidate_targets = decoding.targets_for(spec["categories"])
    paths = layout(config, subject, spec)
    root = paths["root"]
    zoom_group = dec.zoom_group_for_subject(config["dataset_root"], subject)
    dec.print_run_banner(subject, spec, config, root, zoom_group=zoom_group)
    print(f"model tag        : {paths['tag']}")
    print(f"classifiers      : {', '.join(candidate_targets)} (each category vs all other labelled TRs)")

    scans_ = sc.video_scans(config, subject)
    problems = [f"{scan.name}: {p}" for scan in scans_ for p in sc.scan_problems(scan, need_events=True)]
    if problems:
        raise FileNotFoundError("Cannot train, missing inputs:\n  " + "\n  ".join(problems))
    signature, signature_payload = training_signature(config, spec, scans_)

    stored = json.loads(paths["run_config"].read_text()) if paths["run_config"].exists() else {}
    expected = stored.get("targets") or candidate_targets
    outputs = [decoding.classifier_path(root, paths["tag"], t) for t in expected]
    outputs += [paths["feature_mask"]] + [paths["weights"](t) for t in expected]
    outputs += [paths["evaluation"] / f"{paths['tag']}_metrics_overall.csv"]
    if save_pck:
        outputs.append(paths["pck_file"])
    finished = stored.get("training_status") == "complete" and all(Path(p).exists() for p in outputs)
    if finished and not overwrite:
        if stored.get("training_signature") != signature:
            raise RuntimeError(
                f"{root} holds a finished training made from different inputs or settings "
                f"(signature {stored.get('training_signature', '?')[:10]} vs {signature[:10]}).\n"
                "Nothing was changed. Use --overwrite to refit it, or another --output-root."
            )
        dec.log(t0, "Training already complete with identical inputs: reusing the saved classifiers (--overwrite to refit)")
        classifiers = decoding.load_classifiers(root, paths["tag"], expected)
        return paths, classifiers, nib.load(str(paths["feature_mask"])), True
    if root.exists() and any(root.glob("classifiers/*.joblib")) and not overwrite:
        raise FileExistsError(f"{root} holds an unfinished or older training. Use --overwrite to replace it.")

    dec.log(t0, f"=== sub-{subject} | {config['roi']} | {spec['name']} | training ===")
    dec.log(t0, "Extracting the masked BOLD of the video scans")
    data = sc.prepare_training_data(config, spec, subject)
    X = np.vstack(data["X_runs"])
    y = np.concatenate(data["y_runs"])
    groups = np.concatenate(data["hotel_groups"])
    run_ids = np.concatenate(data["run_groups"])
    kept_tr = np.concatenate(data["kept_tr"])
    fd = np.concatenate(data["fd_runs"])
    scan_names = np.concatenate([[scan.name] * len(part) for scan, part in zip(data["scans"], data["kept_tr"])])
    if X.shape[0] == 0:
        raise ValueError("No training samples left after labelling.")
    targets, dropped = decoding.usable_targets(candidate_targets, y, groups)
    for target, reason in dropped.items():
        print(f"WARNING: no {target!r} classifier for sub-{subject}: {reason}", flush=True)
    dec.log(t0, f"Feature matrix: {X.shape[0]} TRs x {X.shape[1]} voxels ({X.dtype})")

    for folder in ("classifiers", "evaluation", "figures", "maps", "decoding", "pck"):
        paths[folder].mkdir(parents=True, exist_ok=True)
    tag = paths["tag"]
    common = dict(subject=f"sub-{subject}", roi=config["roi"], experiment=spec["name"])
    clf_params = classifier_params(config, spec)
    write_run_config(
        paths, "started", subject=subject, group=zoom_group, roi=config["roi"], experiment=spec, model_tag=tag,
        targets=targets, targets_not_trained=dropped, training_signature=signature, training_inputs=signature_payload,
        classifier=clf_params, command=" ".join(sys.argv), overwrite=overwrite, n_decoder_voxels=int(X.shape[1]),
        versions={"sklearn": sklearn.__version__, "numpy": np.__version__, "nibabel": nib.__version__},
    )
    data["feature_mask"].to_filename(str(paths["feature_mask"]))
    evaluation_dir = paths["evaluation"]
    ev.add_identifiers(data["mask_table"], **common).to_csv(evaluation_dir / f"{tag}_training_masks.csv", index=False)
    ev.add_identifiers(training_samples_table(y, groups, run_ids, scan_names), **common).to_csv(
        evaluation_dir / f"{tag}_training_samples.csv", index=False)
    for scan, removed in zip(data["scans"], data["removed_tables"]):
        removed.to_csv(evaluation_dir / f"{scan.name}_removed_volumes.csv", index=False)

    pipeline, _ = dec.build_classifier(random_state=clf_params["random_state"], svc_C=clf_params["C"], estimator="svc")

    dec.log(t0, f"Leave-one-hotel-out cross-validation ({len(targets)} independent classifiers per fold)")
    overall, per_fold, multiclass, confusion, predictions = ev.run_cross_validation(
        X, y, groups, pipeline, targets, positive_proba, tr_index=kept_tr, run_ids=run_ids)
    predictions.insert(0, "scan", scan_names)
    for name, table in (("metrics_overall", overall), ("metrics_per_fold", per_fold), ("metrics_multiclass", multiclass),
                        ("confusion_multiclass", confusion), ("heldout_predictions", predictions)):
        ev.add_identifiers(table, **common).to_csv(evaluation_dir / f"{tag}_{name}.csv", index=False)
    decoding.write_heldout_video(root, config, spec, subject, data["scans"], predictions, targets, zoom_group)

    dec.log(t0, "Fitting the final classifiers on all training TRs")
    classifiers = fit_final_classifiers(X, y, pipeline, targets)
    (root / "classifiers").mkdir(exist_ok=True)
    for target, classifier in classifiers.items():
        path = decoding.classifier_path(root, tag, target)
        joblib.dump(classifier, path, compress=3)
        print(f"  saved {path.name} ({path.stat().st_size / 1e6:.1f} MB, {classifier.n_support_} support vectors)")
    save_weight_maps(classifiers, data["masker"], {**paths, "maps": paths["maps"]})
    if save_pck:
        save_training_data(paths, config, spec, subject, data, X, y, groups, run_ids, scan_names, kept_tr, fd, targets)

    write_run_config(
        paths, "complete", subject=subject, group=zoom_group, roi=config["roi"], experiment=spec, model_tag=tag,
        targets=targets, targets_not_trained=dropped, training_signature=signature, training_inputs=signature_payload,
        classifier=clf_params, command=" ".join(sys.argv), overwrite=overwrite, n_decoder_voxels=int(X.shape[1]),
        n_training_TRs=int(X.shape[0]), training_scans=[scan.name for scan in data["scans"]],
        versions={"sklearn": sklearn.__version__, "numpy": np.__version__, "nibabel": nib.__version__},
        finished=time.strftime("%Y-%m-%d %H:%M:%S"),
    )
    dec.log(t0, f"Training done sub-{subject} -> {root}")
    return paths, classifiers, data["feature_mask"], False


def run_pipeline(subject, config, skip_decoding=False, overwrite=False, tasks=None, save_pck=True):
    subject = dec.normalize_subject(subject)
    paths, classifiers, feature_mask, _ = run_training(subject, config, overwrite=overwrite, save_pck=save_pck)
    if skip_decoding:
        print("Skipping the decoding of the other scans (--skip-decoding).")
        return paths["root"]
    zoom_group = dec.zoom_group_for_subject(config["dataset_root"], subject)
    # After a refit every earlier decoding is stale, so --overwrite also redoes the decoding.
    decoding.run_decoding(subject, config, paths["root"], tasks=tasks, classifiers=classifiers,
                          feature_mask_img=feature_mask, zoom_group=zoom_group, overwrite=overwrite)
    return paths["root"]


def run_decode_only(subject, config, tasks=None, overwrite=False):
    """Apply the already-fitted classifiers of this subject / experiment; no retraining."""
    subject = dec.normalize_subject(subject)
    root = dec.output_dir_for(config, subject, config["_experiment"])
    zoom_group = dec.zoom_group_for_subject(config["dataset_root"], subject)
    return decoding.run_decoding(subject, config, root, tasks=tasks, zoom_group=zoom_group, overwrite=overwrite)


def export_maps(subject, config):
    """Rewrite the weight maps from the saved classifiers (no retraining)."""
    subject = dec.normalize_subject(subject)
    spec = config["_experiment"]
    paths = layout(config, subject, spec)
    classifiers = decoding.load_classifiers(paths["root"], paths["tag"], decoding.trained_targets(paths["root"], spec))
    feature_mask = nib.load(str(paths["feature_mask"]))
    masker = dec.make_masker(feature_mask, tr=float(config["tr"]), smoothing_fwhm=float(config["smoothing_fwhm"]),
                             detrend=bool(config.get("detrend", True)))
    paths["maps"].mkdir(parents=True, exist_ok=True)
    save_weight_maps(classifiers, masker, paths)
    return paths["root"]


# ---------------------------------------------------------------- command line

def parse_args():
    parser = ArgumentParser(
        description="One independent linear SVC per category (face, landscape, sport, room, no-task), trained on the video scans and applied to the other scans.",
    )
    parser.add_argument("--config", type=str, default=str(HERE / "config.json"), help="Shared dataset/ROI config JSON")
    parser.add_argument("--subject", type=str, required=True, help="Subject ID, with or without the sub- prefix")
    parser.add_argument("--roi", type=str, required=True, help="cortical or hippocampal")
    parser.add_argument("--experiment", type=str, help="Named configuration, e.g. 6class_delay4_C1")
    parser.add_argument("--n-classes", dest="n_classes", type=int, choices=dec.N_CLASSES_ALLOWED, help="Labelled categories (map and no-task: see decoder.py)")
    parser.add_argument("--label-mode", dest="label_mode", type=str, help="video or video_questions")
    parser.add_argument("--hrf-delay", dest="hrf_delay", type=float, help="HRF delay in seconds (0 or 4)")
    parser.add_argument("--svc-C", dest="svc_c", type=float, help="Linear SVC C. Overrides config and can be encoded in --experiment")
    parser.add_argument("--fd-censoring", dest="fd_censoring", action="store_true", help="Drop TRs with FD >= fd_threshold (off by default: all TRs kept)")
    parser.add_argument("--output-root", dest="output_root", type=str, default=None, help="Derivative root (default: output_root of the config)")
    parser.add_argument("--overwrite", action="store_true", help="Refit and replace existing results (otherwise finished work is reused and never modified)")
    parser.add_argument("--skip-decoding", dest="skip_decoding", action="store_true", help="Train and cross-validate only; do not decode the other scans")
    parser.add_argument("--decode-only", dest="decode_only", action="store_true", help="Apply the already-fitted classifiers to the other scans; no retraining")
    parser.add_argument("--tasks", nargs="+", choices=list(decoding.TASKS), default=None, help="Scans to decode (default: decode_tasks of the config, i.e. all)")
    parser.add_argument("--maps-only", action="store_true", help="Rewrite the weight maps from the saved classifiers")
    parser.add_argument("--no-pck", dest="no_pck", action="store_true", help="Do not save the training data (pck/)")
    return parser.parse_args()


def main():
    args = parse_args()
    spec = dec.resolve_spec_from_args(args)
    config = dec.apply_roi_config(dec.load_config(dec.resolve_path(args.config)), args.roi)
    config["fd_censoring"] = bool(args.fd_censoring)
    if args.output_root:
        config["output_root"] = args.output_root
    config["_experiment"] = spec
    if spec.get("svc_c") is not None:
        config["svc_C"] = spec["svc_c"]
    if args.maps_only:
        export_maps(args.subject, config)
    elif args.decode_only:
        run_decode_only(args.subject, config, tasks=args.tasks, overwrite=args.overwrite)
    else:
        run_pipeline(args.subject, config, skip_decoding=args.skip_decoding, overwrite=args.overwrite,
                     tasks=args.tasks, save_pck=not (args.no_pck or not config.get("save_pck", True)))


if __name__ == "__main__":
    main()
