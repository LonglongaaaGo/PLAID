import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_curve, roc_auc_score


def evaluate(labels, scores):
    """AUROC, F1-max and the accuracy at the F1-max threshold (ACC-max).

    The F1-max threshold is chosen on the given labels, so F1-max and ACC-max
    are upper bounds of threshold-dependent performance. AUROC is threshold-free.
    """
    labels = np.asarray(labels)
    scores = np.asarray(scores)
    auroc = roc_auc_score(labels, scores)
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    f1 = (2 * precision * recall / (precision + recall + 1e-8))[:-1]
    best = int(np.argmax(f1))
    threshold = thresholds[best]
    acc = accuracy_score(labels, (scores >= threshold).astype(int))
    return {"auroc": auroc, "f1_max": float(f1[best]), "acc_max": acc, "threshold": float(threshold)}
