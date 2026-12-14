#!/usr/bin/env python
"""Leave-one-hotel-out cross-validation of the binary decoders and its metric tables.

For every fold (one held-out hotel) and every category classifier the training set
contains all other hotels only; the scaler and the SVC (with its Platt calibration) are
refitted inside the fold, so nothing about the held-out hotel reaches the classifier.
Every metric is computed on the held-out hotel only.

Tables written to ``evaluation/`` (all begin with the subject / roi / experiment
identifiers, so subjects and ROIs can be stacked with ``collect_evaluation.py``):

    <tag>_metrics_overall.csv      one row per category: fold mean +/- sd and pooled
                                   (all held-out TRs together) accuracy, balanced accuracy,
                                   precision, recall, F1, ROC-AUC, average precision and
                                   the pooled binary confusion matrix (tn, fp, fn, tp)
    <tag>_metrics_per_fold.csv     the same metrics per fold and category (+ tn fp fn tp)
    <tag>_metrics_multiclass.csv   category-vs-category decoding: held-out TRs are assigned
                                   to the classifier with the highest probability; accuracy
                                   and balanced accuracy per fold and pooled
    <tag>_confusion_multiclass.csv true label (map included) x predicted category
    <tag>_heldout_predictions.csv  held-out probability, decision value and prediction of
                                   every classifier at every labelled TR
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import LeaveOneGroupOut
from tqdm.auto import tqdm

POSITIVE = 1
NEGATIVE = 0
METRICS = ("accuracy", "balanced_accuracy", "precision", "recall", "f1", "roc_auc", "average_precision")


def to_binary(y, target):
    return np.where(np.asarray(y) == target, POSITIVE, NEGATIVE).astype(int)


def binary_scores(y_true, y_pred, p_positive):
    """Metrics of one binary classifier on one test set (positive class = the category)."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    n_pos = int((y_true == POSITIVE).sum())
    n_neg = int((y_true == NEGATIVE).sum())
    both = n_pos > 0 and n_neg > 0
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[NEGATIVE, POSITIVE]).ravel()
    return {
        "n_test": int(len(y_true)),
        "n_test_positive": n_pos,
        "n_test_negative": n_neg,
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred) if both else np.nan,
        "precision": precision_score(y_true, y_pred, pos_label=POSITIVE, zero_division=0),
        "recall": recall_score(y_true, y_pred, pos_label=POSITIVE, zero_division=0),
        "f1": f1_score(y_true, y_pred, pos_label=POSITIVE, zero_division=0),
        "roc_auc": roc_auc_score(y_true, p_positive) if both else np.nan,
        "average_precision": average_precision_score(y_true, p_positive, pos_label=POSITIVE) if n_pos else np.nan,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def multiclass_scores(true_label, predicted, categories):
    """Accuracy / balanced accuracy of the argmax assignment, on TRs whose true label has a classifier."""
    true_label = np.asarray(true_label).astype(str)
    predicted = np.asarray(predicted).astype(str)
    keep = np.isin(true_label, categories)
    if not keep.any():
        return {"n_test": 0, "accuracy": np.nan, "balanced_accuracy": np.nan}
    return {
        "n_test": int(keep.sum()),
        "accuracy": accuracy_score(true_label[keep], predicted[keep]),
        "balanced_accuracy": balanced_accuracy_score(true_label[keep], predicted[keep]),
    }


def run_cross_validation(X, y, groups, pipeline, targets, positive_proba, tr_index=None, run_ids=None):
    """Leave-one-hotel-out CV with one binary classifier per target and fold.

    ``positive_proba(classifier, X)`` returns P(target); the decision value is taken from
    ``classifier.decision_function``. Returns (overall, per_fold, multiclass, confusion, predictions).
    """
    y = np.asarray(y).astype(str)
    groups = np.asarray(groups)
    n = len(y)
    splits = list(LeaveOneGroupOut().split(X, y, groups))
    fold_of = np.zeros(n, dtype=int)
    proba = {t: np.full(n, np.nan) for t in targets}
    decision = {t: np.full(n, np.nan) for t in targets}
    predicted = {t: np.full(n, -1, dtype=int) for t in targets}
    y_binary = {t: to_binary(y, t) for t in targets}
    fold_rows, multi_rows = [], []

    for fold, (train, test) in enumerate(tqdm(splits, desc="Cross-validation", unit="fold"), start=1):
        test_hotel = int(np.unique(groups[test])[0])
        fold_of[test] = fold
        for target in targets:
            y_train = y_binary[target][train]
            if np.unique(y_train).size < 2:
                raise ValueError(f"Fold {fold} (hotel {test_hotel}): the training set has a single class for {target!r}")
            classifier = clone(pipeline).fit(X[train], y_train)
            proba[target][test] = positive_proba(classifier, X[test])
            decision[target][test] = classifier.decision_function(X[test])
            predicted[target][test] = classifier.predict(X[test])
            fold_rows.append({
                "category": target, "fold": fold, "test_hotel": test_hotel,
                "n_train": int(len(train)), "n_train_positive": int((y_train == POSITIVE).sum()),
                **binary_scores(y_binary[target][test], predicted[target][test], proba[target][test]),
            })
        scores = np.column_stack([proba[t][test] for t in targets])
        assigned = np.array(targets)[scores.argmax(axis=1)]
        multi_rows.append({"level": "fold", "fold": fold, "test_hotel": test_hotel,
                           **multiclass_scores(y[test], assigned, targets)})

    per_fold = pd.DataFrame(fold_rows)
    overall_rows = []
    for target in targets:
        folds = per_fold[per_fold["category"] == target]
        row = {"category": target, "n_folds": int(len(folds)), "n_samples": int(n),
               "n_positive": int(y_binary[target].sum()), "n_negative": int((1 - y_binary[target]).sum())}
        for metric in METRICS:
            row[f"{metric}_mean"] = folds[metric].mean()
            row[f"{metric}_sd"] = folds[metric].std()
        pooled = binary_scores(y_binary[target], predicted[target], proba[target])
        for metric in METRICS:
            row[f"{metric}_pooled"] = pooled[metric]
        for cell in ("tn", "fp", "fn", "tp"):
            row[f"{cell}_pooled"] = pooled[cell]
        overall_rows.append(row)
    overall = pd.DataFrame(overall_rows)

    all_scores = np.column_stack([proba[t] for t in targets])
    assigned_all = np.array(targets)[all_scores.argmax(axis=1)]
    multi_rows.append({"level": "pooled", "fold": np.nan, "test_hotel": np.nan, **multiclass_scores(y, assigned_all, targets)})
    multiclass = pd.DataFrame(multi_rows)
    multiclass[["fold", "test_hotel"]] = multiclass[["fold", "test_hotel"]].astype("Int64")

    confusion_rows = []
    for label in sorted(set(y)):
        hit = y == label
        for target in targets:
            count = int((assigned_all[hit] == target).sum())
            confusion_rows.append({"true_label": label, "predicted_category": target, "n_TRs": count,
                                   "fraction_of_true_label": count / int(hit.sum()), "n_true_label": int(hit.sum())})
    confusion = pd.DataFrame(confusion_rows)

    predictions = pd.DataFrame({"fold": fold_of, "hotel_id": groups, "true_label": y})
    if run_ids is not None:
        predictions.insert(0, "run", run_ids)
    if tr_index is not None:
        predictions.insert(1 if run_ids is not None else 0, "TR", tr_index)
    for target in targets:
        predictions[f"p_{target}"] = proba[target]
    for target in targets:
        predictions[f"d_{target}"] = decision[target]
    for target in targets:
        predictions[f"pred_{target}"] = predicted[target]

    shown = ["category", "accuracy_mean", "balanced_accuracy_mean", "precision_mean", "recall_mean", "f1_mean", "roc_auc_mean"]
    print(overall[shown].round(3).to_string(index=False))
    pooled_multi = multiclass[multiclass["level"] == "pooled"].iloc[0]
    print(f"category-vs-category (argmax) pooled: accuracy {pooled_multi['accuracy']:.3f}, "
          f"balanced accuracy {pooled_multi['balanced_accuracy']:.3f}")
    return overall, per_fold, multiclass, confusion, predictions


def add_identifiers(frame, **identifiers):
    """Insert the identifier columns (subject, roi, experiment, ...) at the left of ``frame``."""
    frame = frame.copy()
    for position, (name, value) in enumerate(identifiers.items()):
        frame.insert(position, name, value)
    return frame
