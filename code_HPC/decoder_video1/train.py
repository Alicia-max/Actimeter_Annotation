#!/usr/bin/env python
"""

Train the decoder on the video runs only (on the space from run01 video).

Default scheme ``ovr``: one linear SVC per target. Each classifier is that
category versus every other labelled TR, including map and no-task.

Scheme ``multiclass``: one linear SVC on all six video labels together
(map, landscape, sport, face, room, no-task). libsvm fits that model as
one-vs-one pairs inside a single classifier, not as one-versus-the-rest.

    python train.py --subject 06 --roi cortex
    python train.py --subject 06 --roi cortex --scheme multiclass --output-root /path/to/new_dir

Outputs in ``<output_root>/<roi>/6class_delay4_C1/sub-XX/``:

    classifiers/     one compact classifier per target
    maps/            voxel weights of the final classifiers (standardised space)
    evaluation/      leave-one-hotel-out metrics and the held-out predictions
    run_config.json
"""
from __future__ import annotations
import json
import time
from argparse import ArgumentParser
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score,average_precision_score,balanced_accuracy_score,confusion_matrix,f1_score,precision_score,roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut
import nibabel as nib
import common as c

def to_binary(y, target):
    return (np.asarray(y) == target).astype(int)

def binary_scores(y_true, y_pred, score):
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    n_pos = int((y_true == 1).sum())
    n_neg = int((y_true == 0).sum())
    both = n_pos > 0 and n_neg > 0
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) else np.nan
    specificity = tn / (tn + fp) if (tn + fp) else np.nan
    balanced = np.nan if not both else 0.5 * (sensitivity + specificity)
    return {
        "n_test": int(len(y_true)),
        "n_positive": n_pos,
        "n_negative": n_neg,
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced,
        "precision": precision_score(y_true, y_pred, pos_label=1, zero_division=0),
        "f1": f1_score(y_true, y_pred, pos_label=1, zero_division=0),
        "roc_auc": roc_auc_score(y_true, score) if both else np.nan,
        "average_precision": average_precision_score(y_true, score) if n_pos else np.nan,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp)}


def cross_validate(X, y, hotels, pipeline, targets):
    """Leave-one-hotel-out. Returns overall, per-fold, multiclass, confusion, predictions."""
    y = np.asarray(y).astype(str)
    hotels = np.asarray(hotels)
    n = len(y)
    splits = list(LeaveOneGroupOut().split(X, y, hotels))
    fold_of = np.zeros(n, dtype=int)
    proba = {target: np.full(n, np.nan) for target in targets}
    decision = {target: np.full(n, np.nan) for target in targets}
    predicted = {target: np.full(n, -1, dtype=int) for target in targets}
    y_bin = {target: to_binary(y, target) for target in targets}
    fold_rows = []
    for fold, (train, test) in enumerate(splits, start=1):
        test_hotel = int(np.unique(hotels[test])[0])
        fold_of[test] = fold
        print(f"fold {fold}/{len(splits)}  held-out hotel {test_hotel}  ({len(test)} TRs)", flush=True)
        for target in targets:
            y_train = y_bin[target][train]
            if np.unique(y_train).size < 2:
                raise ValueError(f"Hotel {test_hotel}: training set has a single class for {target!r}")
            t_fit = time.time()
            clf = clone(pipeline).fit(X[train], y_train)
            print(f"  {target}: fit in {time.time() - t_fit:.0f}s", flush=True)
            proba[target][test] = clf.predict_proba(X[test])[:, 1]
            decision[target][test] = clf.decision_function(X[test])
            predicted[target][test] = clf.predict(X[test])
            fold_rows.append({"category": target,"fold": fold,"test_hotel": test_hotel,"n_train": int(len(train)),
                **binary_scores(y_bin[target][test], predicted[target][test], proba[target][test])})
    per_fold = pd.DataFrame(fold_rows)
    overall_rows = []
    for target in targets:
        part = per_fold[per_fold["category"] == target]
        pooled = binary_scores(y_bin[target], predicted[target], proba[target])
        overall_rows.append({
            "category": target,
            "n_folds": int(len(part)),
            "n_TRs": n,
            "n_positive": int(y_bin[target].sum()),
            "accuracy_mean": part["accuracy"].mean(),
            "accuracy_sd": part["accuracy"].std(),
            "balanced_accuracy_mean": part["balanced_accuracy"].mean(),
            "balanced_accuracy_sd": part["balanced_accuracy"].std(),
            "precision_mean": part["precision"].mean(),
            "precision_sd": part["precision"].std(),
            "f1_mean": part["f1"].mean(),
            "f1_sd": part["f1"].std(),
            "precision_pooled": pooled["precision"],
            "f1_pooled": pooled["f1"],
            "roc_auc_mean": part["roc_auc"].mean(),
            "roc_auc_sd": part["roc_auc"].std(),
            "roc_auc_pooled": pooled["roc_auc"],
            "average_precision_pooled": pooled["average_precision"],
            "tn": pooled["tn"],
            "fp": pooled["fp"],
            "fn": pooled["fn"],
            "tp": pooled["tp"],
        })
    overall = pd.DataFrame(overall_rows)
    scores = np.column_stack([proba[target] for target in targets])
    assigned = np.array(targets)[np.nanargmax(scores, axis=1)]
    scored = np.isin(y, targets)
    multiclass = pd.DataFrame([{"n_TRs": int(scored.sum()), "accuracy": accuracy_score(y[scored], assigned[scored]) if scored.any() else np.nan, "balanced_accuracy": balanced_accuracy_score(y[scored], assigned[scored]) if scored.any() else np.nan}])
    confusion_rows = []
    for label in list(dict.fromkeys(y)):
        hit = y == label
        for target in targets:
            count = int((assigned[hit] == target).sum())
            confusion_rows.append({
                "true_label": label,
                "predicted": target,
                "n_TRs": count,
                "fraction": count / int(hit.sum()),
            })
    confusion = pd.DataFrame(confusion_rows)
    predictions = pd.DataFrame({"fold": fold_of, "hotel_id": hotels, "true_label": y})
    for target in targets:
        predictions[f"p_{target}"] = proba[target]
        predictions[f"d_{target}"] = decision[target]
    return overall, per_fold, multiclass, confusion, predictions


def _class_scores(y_true, y_pred, labels):
    y_true = np.asarray(y_true).astype(str)
    y_pred = np.asarray(y_pred).astype(str)
    if len(y_true) == 0:
        return {"n_TRs": 0, "accuracy": np.nan, "balanced_accuracy": np.nan}
    matrix = confusion_matrix(y_true, y_pred, labels=list(labels))
    support = matrix.sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        recall = np.divide(np.diag(matrix), support, out=np.full(len(labels), np.nan), where=support > 0)
    return {
        "n_TRs": int(len(y_true)),
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": float(np.nanmean(recall)),
    }


def cross_validate_multiclass(X, y, hotels, pipeline, classes, content):
    """Leave-one-hotel-out with one multi-class SVC per fold.

    ``classes`` are the labels the model is trained to predict.
    ``content`` is the subset used for the extra accuracy row (face, landscape, sport, room).
    """
    y = np.asarray(y).astype(str)
    hotels = np.asarray(hotels)
    classes = list(classes)
    content = [label for label in content if label in classes]
    n = len(y)
    splits = list(LeaveOneGroupOut().split(X, y, hotels))
    fold_of = np.zeros(n, dtype=int)
    proba = {label: np.full(n, np.nan) for label in classes}
    decision = {label: np.full(n, np.nan) for label in classes}
    assigned = np.empty(n, dtype=object)
    y_bin = {label: to_binary(y, label) for label in classes}
    fold_rows = []
    multi_rows = []
    for fold, (train, test) in enumerate(splits, start=1):
        test_hotel = int(np.unique(hotels[test])[0])
        fold_of[test] = fold
        missing = [label for label in classes if label not in set(y[train])]
        if missing:
            raise ValueError(f"Hotel {test_hotel}: training set has no {missing} TRs")
        print(f"fold {fold}/{len(splits)}  held-out hotel {test_hotel}  ({len(test)} TRs)", flush=True)
        t_fit = time.time()
        clf = clone(pipeline).fit(X[train], y[train])
        print(f"  multi-class fit in {time.time() - t_fit:.0f}s  classes={', '.join(map(str, clf.classes_))}", flush=True)
        class_index = {label: i for i, label in enumerate(clf.classes_)}
        probabilities = clf.predict_proba(X[test])
        scores = clf.decision_function(X[test])
        assigned[test] = clf.predict(X[test])
        for label in classes:
            column = class_index[label]
            proba[label][test] = probabilities[:, column]
            decision[label][test] = scores[:, column]
            fold_rows.append({
                "category": label,
                "fold": fold,
                "test_hotel": test_hotel,
                "n_train": int(len(train)),
                **binary_scores(y_bin[label][test], (assigned[test] == label).astype(int), proba[label][test]),
            })
        multi_rows.append({"subset": "all", "level": "fold", "fold": fold, "test_hotel": test_hotel, **_class_scores(y[test], assigned[test], classes)})
        keep = np.isin(y[test], content)
        multi_rows.append({"subset": "content", "level": "fold", "fold": fold, "test_hotel": test_hotel, **_class_scores(y[test][keep], assigned[test][keep], content)})
    per_fold = pd.DataFrame(fold_rows)
    overall_rows = []
    for label in classes:
        part = per_fold[per_fold["category"] == label]
        pooled = binary_scores(y_bin[label], (assigned == label).astype(int), proba[label])
        overall_rows.append({
            "category": label,
            "n_folds": int(len(part)),
            "n_TRs": n,
            "n_positive": int(y_bin[label].sum()),
            "accuracy_mean": part["accuracy"].mean(),
            "accuracy_sd": part["accuracy"].std(),
            "balanced_accuracy_mean": part["balanced_accuracy"].mean(),
            "balanced_accuracy_sd": part["balanced_accuracy"].std(),
            "precision_mean": part["precision"].mean(),
            "precision_sd": part["precision"].std(),
            "f1_mean": part["f1"].mean(),
            "f1_sd": part["f1"].std(),
            "precision_pooled": pooled["precision"],
            "f1_pooled": pooled["f1"],
            "roc_auc_mean": part["roc_auc"].mean(),
            "roc_auc_sd": part["roc_auc"].std(),
            "roc_auc_pooled": pooled["roc_auc"],
            "average_precision_pooled": pooled["average_precision"],
            "tn": pooled["tn"],
            "fp": pooled["fp"],
            "fn": pooled["fn"],
            "tp": pooled["tp"],
        })
    overall = pd.DataFrame(overall_rows)
    multi_rows.append({"subset": "all", "level": "pooled", "fold": np.nan, "test_hotel": np.nan, **_class_scores(y, assigned, classes)})
    keep = np.isin(y, content)
    multi_rows.append({"subset": "content", "level": "pooled", "fold": np.nan, "test_hotel": np.nan, **_class_scores(y[keep], assigned[keep], content)})
    multiclass = pd.DataFrame(multi_rows)
    confusion_rows = []
    for label in classes:
        hit = y == label
        n_hit = int(hit.sum())
        for predicted in classes:
            count = int((assigned[hit] == predicted).sum()) if n_hit else 0
            confusion_rows.append({
                "true_label": label,
                "predicted": predicted,
                "n_TRs": count,
                "fraction": count / n_hit if n_hit else np.nan,
            })
    confusion = pd.DataFrame(confusion_rows)
    predictions = pd.DataFrame({"fold": fold_of, "hotel_id": hotels, "true_label": y, "predicted": assigned})
    for label in classes:
        predictions[f"p_{label}"] = proba[label]
        predictions[f"d_{label}"] = decision[label]
    return overall, per_fold, multiclass, confusion, predictions


def check_targets(y, hotels, targets):
    """Every target must occur in at least two hotels, or a fold has no positive example."""
    y = np.asarray(y).astype(str)
    hotels = np.asarray(hotels)
    for target in targets:
        n_hotels = len(np.unique(hotels[y == target]))
        n_trs = int((y == target).sum())
        print(f"  {target}: {n_trs} TRs in {n_hotels} hotels", flush=True)
        if n_hotels < 2:
            raise ValueError(f"{target!r} is in {n_hotels} hotel(s); leave-one-hotel-out needs at least 2")

def stack_runs(masker, scans, config):
    """Labelled TRs of every video run, stacked. Unlabelled TRs are dropped."""
    categories = list(config["categories"])
    delay = float(config["hrf_delay"])
    tr = float(config["tr"])
    pieces_X, pieces_y, pieces_hotel, pieces_run, pieces_tr = [], [], [], [], []
    for scan in scans:
        events = pd.read_csv(c.events_path(config, scan["bold"]), sep="\t")
        signal, total = c.extract(masker, scan["bold"]) #trasform 4D into 2D signal 
        labels, hotels = c.label_volumes(
            events, signal.shape[0], tr, delay, categories, config["no_task"],
            label_events=config.get("label_events", "video"))
        keep = labels != ""
        print(f"  {scan['bold'].name}: {int(keep.sum())}/{signal.shape[0]} labelled TRs,(file has {total} volumes)",flush=True)
        pieces_X.append(signal[keep])
        pieces_y.append(labels[keep])
        pieces_hotel.append(hotels[keep])
        pieces_run.append(np.full(int(keep.sum()), scan["run"], dtype=object))
        pieces_tr.append(np.flatnonzero(keep))
    return {"X": np.vstack(pieces_X),"y": np.concatenate(pieces_y),"hotel": np.concatenate(pieces_hotel),"run": np.concatenate(pieces_run),"TR": np.concatenate(pieces_tr)}

def save_pairwise_weights(masker, coef, classes, maps_dir, subject, roi):
    """One map per one-vs-one hyperplane, in the same standardised space as the OvR maps."""
    maps_dir.mkdir(parents=True, exist_ok=True)
    classes = list(classes)
    pair = 0
    for i, first in enumerate(classes):
        for second in classes[i + 1:]:
            image = masker.inverse_transform(np.asarray(coef[pair], dtype=np.float64)[np.newaxis, :])
            path = maps_dir / f"sub-{c.subject_id(subject)}_roi-{c.roi_name(roi)}_category-{first}_vs_{second}_weights.nii.gz"
            image.to_filename(str(path))
            print(f"saved {path.name}", flush=True)
            pair += 1
    if pair != len(coef):
        raise RuntimeError(f"Wrote {pair} pairwise maps for {len(coef)} hyperplanes")


def save_weights(masker, classifiers, maps_dir, subject, roi):
    maps_dir.mkdir(parents=True, exist_ok=True)
    for target, clf in classifiers.items():
        image = masker.inverse_transform(clf.coef_[np.newaxis, :].astype(np.float64))
        path = maps_dir / f"sub-{c.subject_id(subject)}_roi-{c.roi_name(roi)}_category-{target}_weights.nii.gz"
        image.to_filename(str(path))
        print(f"saved {path.name}", flush=True)

def train_subject(config, subject, roi, overwrite=False):
    t0 = time.time()
    subject = c.subject_id(subject)
    roi = c.roi_name(roi)
    targets = list(config["targets"])
    scheme = str(config.get("scheme") or "ovr").strip().lower()
    if scheme not in {"ovr", "multiclass"}:
        raise ValueError(f"scheme must be ovr or multiclass, got {scheme!r}")
    if scheme == "multiclass" and str(config.get("svc_solver") or "libsvm").strip().lower() == "liblinear":
        raise ValueError("The multi-class fit uses libsvm. Leave the solver unset.")
    classes = list(config["categories"]) if scheme == "multiclass" else targets
    unknown = [target for target in classes if target not in config["categories"]]
    if unknown:
        raise ValueError(f"targets {unknown} are not in categories {config['categories']}")
    folder = c.output_dir(config, subject, roi)
    done = folder / "run_config.json"
    #check if the done file is complete before re-running the training
    if done.is_file() and not overwrite:
        stored = json_load(done)
        same_filter = stored.get("high_pass") == c.high_pass_hz(config)
        same_labels = stored.get("label_events", "video") == str(config.get("label_events") or "video")
        same_scheme = stored.get("scheme", "ovr") == scheme
        same_smooth = c.smoothing_fwhm({"smoothing_fwhm": stored.get("smoothing_fwhm")}) == c.smoothing_fwhm(config)
        saved_classes = stored.get("classes", stored.get("targets", classes))
        if stored.get("status") == "complete" and not same_smooth and not overwrite:
            raise RuntimeError(
                f"Saved decoder smoothing_fwhm is {stored.get('smoothing_fwhm')}, "
                f"current config is {config.get('smoothing_fwhm')}. "
                "Use a new output directory, or pass --overwrite to refit."
            )
        if stored.get("status") == "complete" and same_filter and same_labels and same_scheme and same_smooth and all(c.classifier_path(folder, subject, roi, t).is_file() for t in saved_classes):
            c.log(t0, f"sub-{subject} {roi} already trained in {folder}  (--overwrite to refit)")
            return folder
        if stored.get("status") == "complete" and not same_filter:
            c.log(t0, f"sub-{subject} {roi}: saved fit used high_pass={stored.get('high_pass')}, refitting at {c.high_pass_hz(config)} Hz")

    scans = c.video_scans(config, subject) #get the video scans for the subject (the 2 runs from pre-processed data)
    mask_file = c.mask_path(config, subject, roi) #get the mask for the subject and roi
    if not mask_file.is_file():
        raise FileNotFoundError(f"Mask not found: {mask_file}")
    for scan in scans:
        events = c.events_path(config, scan["bold"])
        if not events.is_file():
            raise FileNotFoundError(f"Events not found: {events}")

    print("=" * 72)
    print(f"subject     : sub-{subject}")
    print(f"roi         : {roi}")
    print(f"experiment  : {c.experiment_name(config)}")
    print(f"labels      : {config.get('label_events', 'video')}")
    print(f"classes     : {', '.join(config['categories'])}")
    if scheme == "multiclass":
        print(f"classifiers : one multi-class SVC on {', '.join(classes)}  (libsvm one-vs-one, not one-vs-rest)")
    else:
        print(f"classifiers : {', '.join(targets)}  (each vs all other labelled TRs)")
    print(f"HRF delay   : {config['hrf_delay']} s")
    print(f"detrend     : {config['detrend']}    standardize: False    high_pass: {c.high_pass_hz(config)} Hz    low_pass: none")
    print(f"smoothing   : {config.get('smoothing_fwhm')}")
    print(f"training    : video runs only")
    print(f"SVC         : {config.get('svc_solver', 'libsvm')}  C={config['svc_C']}  class_weight=balanced  scheme={scheme}")
    print(f"CV          : leave-one-hotel-out")
    print(f"mask        : {mask_file}")
    print(f"output      : {folder}")
    for scan in scans:
        note = f"({scan['note']})" if scan["note"] else ""
        print(f"video: {scan['bold'].name}{note}")
    print("=" * 72, flush=True)

    mask_img = nib.load(mask_file)
    c.log(t0, f"Mask: {int(np.asanyarray(mask_img.dataobj).sum())} voxels")
    masker = c.make_masker(mask_img, config)
    c.log(t0, "Extracting the video runs (mask, then detrend)")
    data = stack_runs(masker, scans, config)
    X, y, hotels = data["X"], data["y"], data["hotel"]
    c.log(t0, f"Feature matrix: {X.shape[0]} TRs x {X.shape[1]} voxels")
    if X.shape[0] == 0:
        raise ValueError("No labelled TR in the video runs")
    check_targets(y, hotels, classes)
    if scheme == "multiclass":
        extra = sorted(set(y.astype(str)) - set(classes))
        if extra:
            raise ValueError(f"Labelled TRs include {extra}, which are not in the multi-class list {classes}")

    for name in ("classifiers", "evaluation", "maps"):
        (folder / name).mkdir(parents=True, exist_ok=True)
        
    counts = (pd.DataFrame({"run": data["run"], "hotel_id": hotels, "label": y}).groupby(["run", "hotel_id", "label"], sort=True).size().rename("n_TRs").reset_index())
    pipeline = c.build_classifier(config)
    if scheme == "multiclass":
        c.log(t0, f"Leave-one-hotel-out (1 multi-class SVC x {len(np.unique(hotels))} hotels)")
        overall, per_fold, multiclass, confusion, predictions = cross_validate_multiclass(X, y, hotels, pipeline, classes, targets)
    else:
        c.log(t0, f"Leave-one-hotel-out ({len(targets)} classifiers x {len(np.unique(hotels))} hotels)")
        overall, per_fold, multiclass, confusion, predictions = cross_validate(X, y, hotels, pipeline, targets)
    predictions.insert(0, "TR", data["TR"])
    predictions.insert(0, "run", data["run"])
    predictions.insert(0, "time", data["TR"] * float(config["tr"]))
    evaluation = folder / "evaluation"
    
    def stamp(frame):
        frame = frame.copy()
        frame.insert(0, "experiment", c.experiment_name(config))
        frame.insert(0, "roi", roi)
        frame.insert(0, "subject", f"sub-{subject}")
        return frame

    stamp(overall).to_csv(evaluation / "metrics_overall.csv", index=False)
    stamp(per_fold).to_csv(evaluation / "metrics_per_fold.csv", index=False)
    stamp(multiclass).to_csv(evaluation / "metrics_multiclass.csv", index=False)
    stamp(confusion).to_csv(evaluation / "confusion.csv", index=False)
    stamp(predictions).to_csv(evaluation / "heldout_predictions.csv", index=False)
    stamp(counts).to_csv(evaluation / "training_counts.csv", index=False)
    print(overall[["category", "balanced_accuracy_mean", "precision_mean", "f1_mean", "roc_auc_mean", "roc_auc_pooled"]].round(3).to_string(index=False),flush=True)
    if scheme == "multiclass":
        pooled = multiclass[multiclass["level"] == "pooled"][["subset", "n_TRs", "accuracy", "balanced_accuracy"]]
        print(pooled.round(3).to_string(index=False), flush=True)
    c.log(t0, "Fitting the final classifiers on all labelled TRs")
    classifiers = {}
    if scheme == "multiclass":
        fitted = clone(pipeline).fit(X, y.astype(str))
        compact = c.compact_multiclass(fitted, X)
        for label in compact.classes_:
            view = c.MultiClassColumn(compact, label)
            path = c.classifier_path(folder, subject, roi, label)
            joblib.dump(view, path, compress=3)
            classifiers[str(label)] = view
            print(f"  saved {path.name} ({path.stat().st_size / 1e6:.1f} MB, {compact.n_support_} support vectors)", flush=True)
        save_pairwise_weights(masker, compact.coef_, compact.classes_, folder / "maps", subject, roi)
    else:
        for target in targets:
            fitted = clone(pipeline).fit(X, to_binary(y, target))
            compact = c.compact_classifier(fitted, X)
            path = c.classifier_path(folder, subject, roi, target)
            joblib.dump(compact, path, compress=3)
            classifiers[target] = compact
            print(f"  saved {path.name} ({path.stat().st_size / 1e6:.1f} MB, {compact.n_support_} support vectors)", flush=True)
        save_weights(masker, classifiers, folder / "maps", subject, roi)
    c.save_json(done, {
        "status": "complete",
        "subject": f"sub-{subject}",
        "roi": roi,
        "experiment": c.experiment_name(config),
        "scheme": scheme,
        "categories": list(config["categories"]),
        "classes": list(classes),
        "targets": list(classes) if scheme == "multiclass" else targets,
        "content_targets": targets,
        "hrf_delay": float(config["hrf_delay"]),
        "tr": float(config["tr"]),
        "smoothing_fwhm": config.get("smoothing_fwhm"),
        "detrend": bool(config["detrend"]),
        "standardize": False,
        "label_events": str(config.get("label_events") or "video"),
        "high_pass": c.high_pass_hz(config),
        "low_pass": None,
        "svc_C": float(config["svc_C"]),
        "svc_solver": str(config.get("svc_solver") or "libsvm"),
        "random_state": int(config["random_state"]),
        "cv": "leave-one-hotel-out",
        "n_voxels": int(X.shape[1]),
        "n_TRs": int(X.shape[0]),
        "mask": str(mask_file),
        "video": [str(scan["bold"]) for scan in scans],
        "finished": time.strftime("%Y-%m-%d %H:%M:%S")})
    c.log(t0, f"Done sub-{subject} {roi} -> {folder}")
    return folder

def json_load(path):
    return json.loads(Path(path).read_text())

def parse_args():
    parser = ArgumentParser(description="Train the video decoder, one-vs-rest or one multi-class SVC.")
    parser.add_argument("--config", default=str(Path(__file__).resolve().parent/"config.json"))
    parser.add_argument("--subject", required=True)
    parser.add_argument("--roi", required=True, help="cortex or hippocampus")
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--high-pass-period", type=float, default=None, help="Seconds. 0 turns the high-pass off. Default: the config value.")
    parser.add_argument("--smoothing-fwhm", type=float, default=None, help="FWHM in mm. 0 turns smoothing off. Default: the config value.")
    parser.add_argument("--svc-C", type=float, default=None, help="SVC penalty C. Default: the config value. The folder label includes this value.")
    parser.add_argument("--mask-suffix", default=None, help="Use sub-XX_<roi>_mask_<suffix>.nii.gz. Example: new.")
    parser.add_argument("--mask-stem", default=None, help="Replace the ROI token in the mask name. MTL selects sub-XX_MTL_mask.nii.gz.")
    parser.add_argument("--label-events", default=None, choices=["video", "question"], help="video clips, or the memory questions in the same runs.")
    parser.add_argument("--solver", default=None, choices=["libsvm", "liblinear"], help="libsvm is the default. liblinear is the fast linear solver.")
    parser.add_argument("--scheme", default=None, choices=["ovr", "multiclass"], help="ovr is one classifier per target. multiclass is one SVC on all video labels.")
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
    train_subject(config, args.subject, args.roi, overwrite=args.overwrite)

if __name__ == "__main__":
    main()
