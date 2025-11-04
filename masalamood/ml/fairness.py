from typing import Iterable, List, Dict, Optional
import numpy as np
from fairlearn.metrics import MetricFrame, selection_rate, accuracy_score


def group_fairness_metrics(
    y_true: Iterable[int],
    y_pred: Iterable[int],
    sensitive_features: Iterable,
) -> Dict:
    """
    Compute simple group fairness metrics: accuracy and selection rate by group.
    sensitive_features can be language tags or other group labels per example.
    """
    mf_acc = MetricFrame(
        metrics=accuracy_score,
        y_true=y_true,
        y_pred=y_pred,
        sensitive_features=sensitive_features,
    )
    mf_sel = MetricFrame(
        metrics=selection_rate,
        y_true=y_true,
        y_pred=y_pred,
        sensitive_features=sensitive_features,
    )

    return {
        "overall": {
            "accuracy": float(mf_acc.overall),
            "selection_rate": float(mf_sel.overall),
        },
        "by_group": {
            "accuracy": mf_acc.by_group.to_dict(),
            "selection_rate": mf_sel.by_group.to_dict(),
        },
        "disparity": {
            "accuracy_diff": float(mf_acc.difference(method="between_groups")),
            "selection_rate_diff": float(mf_sel.difference(method="between_groups")),
        },
    }


