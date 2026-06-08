from sklearn.utils.class_weight import (
    compute_class_weight
)

import numpy as np


def compute_global_class_weights(
    y_train
):

    classes = np.unique(y_train)

    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=y_train
    )

    return dict(
        zip(classes, weights)
    )