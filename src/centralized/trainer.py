import numpy as np

from src.metrics.classification_metrics import (
    evaluate_binary_classifier
)


class CentralizedTrainer:

    """
    Centralized learning baseline.
    """

    def __init__(
        self,
        model,
        batch_size,
        epochs,
        class_weights=None,
        verbose=0
    ):
        self.model = model
        self.batch_size = batch_size
        self.epochs = epochs
        self.class_weights = class_weights
        self.verbose = verbose
        self.metrics = None
        self.history = None

    def train(
        self,
        X_train,
        y_train
    ):
        self.history = self.model.fit(
            X_train,
            y_train,
            epochs=self.epochs,
            batch_size=self.batch_size,
            class_weight=self.class_weights,
            verbose=self.verbose
        )

    def evaluate(
        self,
        X_test,
        y_test
    ):

        y_prob = self.model.predict(
            X_test,
            verbose=0
        )

        y_prob = y_prob.flatten()

        y_pred = (
            y_prob >= 0.5
        ).astype(int)

        metrics = (
            evaluate_binary_classifier(
                y_true=y_test,
                y_pred=y_pred,
                y_prob=y_prob
            )
        )
        self.metrics = metrics
        return metrics
    
    def get_history(self):

        return self.history