#!/usr/bin/env python
"""Compact storage of the fitted linear binary classifiers.

The decoders are ``Pipeline(StandardScaler, SVC(kernel="linear", probability=True))``.
A fitted sklearn ``SVC`` keeps every support vector in dense float64
(n_support x n_voxels, ~150 MB for a cortical decoder), whereas a *linear* SVC is fully
described by

    * the scaler mean / scale                      (n_voxels each)
    * the hyperplane ``coef_`` and ``intercept_``   (n_voxels + 1)
    * the two Platt-scaling parameters ``probA_``, ``probB_``

``CompactLinearSVC`` stores only these (~1.5 MB) and reproduces ``decision_function`` and
``predict_proba`` of the sklearn pipeline: the decision values are identical up to
floating point, and the probabilities follow libsvm's own prediction rule (Platt sigmoid
followed by its pairwise-coupling iteration, which is not exactly the sigmoid for
two classes). ``compact_pipeline`` checks that equivalence on the training data before
anything is saved.

Conventions (all targets are binary, ``classes_ = [0, 1]``, 1 = the target category):

    decision_function > 0   <=> predicted class 1 (the target category)
    predict_proba[:, 1]     =  P(target category), Platt-calibrated
    coef_                   =  voxel weights in the *standardised* feature space
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MIN_PROB = 1e-7  # libsvm clamps the pairwise probabilities to [MIN_PROB, 1 - MIN_PROB]


def _sigmoid_predict(decision_value, prob_a, prob_b):
    """libsvm ``sigmoid_predict``: probability of the first libsvm label."""
    f_apb = decision_value * prob_a + prob_b
    out = np.empty_like(f_apb, dtype=float)
    pos = f_apb >= 0
    out[pos] = np.exp(-f_apb[pos]) / (1.0 + np.exp(-f_apb[pos]))
    out[~pos] = 1.0 / (1.0 + np.exp(f_apb[~pos]))
    return out


def _two_class_coupling(r01):
    """libsvm ``multiclass_probability`` for k = 2: the first label's probability for one sample."""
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


@dataclass
class CompactLinearSVC:
    """Standardise, project on ``coef_``, calibrate: a fitted binary linear SVC without its support vectors."""

    mean_: np.ndarray
    scale_: np.ndarray
    coef_: np.ndarray
    intercept_: float
    prob_a_: float
    prob_b_: float
    classes_: np.ndarray
    C: float = float("nan")
    n_support_: int = 0

    @property
    def n_features_in_(self):
        return int(self.coef_.size)

    def _scaled(self, X):
        X = np.asarray(X)
        if X.ndim != 2 or X.shape[1] != self.n_features_in_:
            raise ValueError(f"X has shape {X.shape}, expected (n, {self.n_features_in_})")
        return (X - self.mean_) / self.scale_

    def decision_function(self, X):
        """Signed distance to the hyperplane; positive = target category."""
        return self._scaled(X) @ self.coef_ + self.intercept_

    def predict_proba(self, X):
        """(n, 2) probabilities in ``classes_`` order, as sklearn's ``SVC.predict_proba``."""
        decision = np.atleast_1d(self.decision_function(X))
        # libsvm works with the opposite sign of sklearn's binary decision function.
        pairwise = np.clip(_sigmoid_predict(-decision, self.prob_a_, self.prob_b_), MIN_PROB, 1 - MIN_PROB)
        p_first = np.array([_two_class_coupling(value) for value in pairwise])
        return np.column_stack([p_first, 1.0 - p_first])

    def predict(self, X):
        return self.classes_[(self.decision_function(X) > 0).astype(int)]

    def positive_proba(self, X):
        return self.predict_proba(X)[:, 1]


def compact_pipeline(pipeline, X_check=None, atol=1e-5):
    """Compact version of a fitted ``Pipeline(scaler, svc)``; verified on ``X_check`` when given."""
    scaler = pipeline.named_steps["scaler"]
    svc = pipeline.named_steps["svc"]
    if svc.kernel != "linear":
        raise ValueError("Only linear SVCs can be compacted")
    classes = np.asarray(svc.classes_)
    if classes.tolist() != [0, 1]:
        raise ValueError(f"Expected binary classes [0, 1], got {classes.tolist()}")
    compact = CompactLinearSVC(
        mean_=np.asarray(scaler.mean_, dtype=np.float64),
        scale_=np.asarray(scaler.scale_, dtype=np.float64),
        coef_=np.asarray(svc.coef_, dtype=np.float64)[0],
        intercept_=float(svc.intercept_[0]),
        prob_a_=float(svc.probA_[0]),
        prob_b_=float(svc.probB_[0]),
        classes_=classes,
        C=float(svc.C),
        n_support_=int(np.sum(svc.n_support_)),
    )
    if X_check is not None:
        check_equivalent(pipeline, compact, X_check, atol=atol)
    return compact


def check_equivalent(pipeline, compact, X, atol=1e-5):
    """Raise when the compact classifier does not reproduce the sklearn pipeline on ``X``."""
    X = np.asarray(X)[:2000]
    d_diff = float(np.max(np.abs(pipeline.decision_function(X) - compact.decision_function(X))))
    p_diff = float(np.max(np.abs(pipeline.predict_proba(X) - compact.predict_proba(X))))
    same_labels = bool(np.array_equal(pipeline.predict(X), compact.predict(X)))
    if d_diff > atol or p_diff > atol or not same_labels:
        raise RuntimeError(
            f"Compact classifier differs from sklearn (decision {d_diff:.2e}, proba {p_diff:.2e}, labels equal: {same_labels})"
        )
    return d_diff, p_diff
