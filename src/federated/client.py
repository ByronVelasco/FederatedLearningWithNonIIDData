from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class FederatedClient:
    """
    Federated learning client.

    Stores all information associated with
    a client participating in FL training.
    """

    client_id: int
    region_id: int
    X_train: np.ndarray
    X_test: np.ndarray
    y_train: pd.Series
    y_test: pd.Series

    def train_samples(self) -> int:
        return len(self.y_train)

    def test_samples(self) -> int:
        return len(self.y_test)

    def total_samples(self) -> int:
        return (
            self.train_samples()
            + self.test_samples()
        )

    def positive_rate(self) -> float:
        return (
            self.y_train.mean()
        )

    def summary(self):
        print("\n" + "=" * 60)
        print(
            f"Client {self.client_id}"
        )
        print("=" * 60)
        print(
            f"Region: {self.region_id}"
        )
        print(
            f"Train samples: "
            f"{self.train_samples()}"
        )
        print(
            f"Test samples: "
            f"{self.test_samples()}"
        )
        print(
            f"Total samples: "
            f"{self.total_samples()}"
        )
        print(
            f"Positive rate: "
            f"{self.positive_rate():.4f}"
        )