"""Validation threshold selection with strict greater-than decisions."""

import numpy as np
from sklearn.metrics import roc_auc_score

GRID = np.linspace(0.05, 0.95, 19)


def eval_prob_metrics(prob_np, y_np):
    p = np.asarray(prob_np, dtype=np.float64)
    positives = int(y_np.sum())
    scores = []
    for t in GRID:
        hit = p > t
        tp = int(y_np[hit].sum())
        fp = int(hit.sum()) - tp
        fn = positives - tp
        tn = len(y_np) - positives - fp
        scores.append(tp / (2 * tp + fp + fn + 1e-10) + tn / (2 * tn + fp + fn + 1e-10))
    i = int(np.argmax(scores))
    return dict(
        Macro_F1=float(scores[i]),
        AUROC=float(roc_auc_score(y_np, p)),
        threshold=float(GRID[i]),
    )
