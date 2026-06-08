import numpy as np

from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    fbeta_score,
    recall_score,
    roc_auc_score
)


def evaluate_binary_classifier(
    y_true,
    y_pred,
    y_prob
):

    metrics = {

        "roc_auc":

            roc_auc_score(
                y_true,
                y_prob
            ),

        "pr_auc":

            average_precision_score(
                y_true,
                y_prob
            ),

        "recall":

            recall_score(
                y_true,
                y_pred
            ),

        "f2_score":

            fbeta_score(
                y_true,
                y_pred,
                beta=2
            ),

        "balanced_accuracy":

            balanced_accuracy_score(
                y_true,
                y_pred
            )
    }

    return metrics

def print_metrics(
    metrics
):

    print("\n" + "=" * 60)
    print("EVALUATION METRICS")
    print("=" * 60)

    for metric, value in metrics.items():

        print(
            f"{metric:20s}: "
            f"{value:.4f}"
        )