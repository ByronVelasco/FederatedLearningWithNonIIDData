from pathlib import Path

import pandas as pd


class DatasetLoader:
    """
    Generic dataset loader for the FL experiments.
    """

    def __init__(
        self,
        dataset_name,
        dataset_path,
        target_column
    ):

        self.dataset_name = dataset_name
        self.dataset_path = Path(dataset_path)
        self.target_column = target_column

        self.data = None

    def load(self):
        """
        Load dataset from CSV file.
        """

        self.data = pd.read_csv(self.dataset_path)

        return self.data
    
    def apply_target_mapping(
    self,
    mapping
    ):

        if self.data is None:

            raise ValueError(
                "Dataset must be loaded first."
            )

        self.data[self.target_column] = (
            self.data[self.target_column]
            .map(mapping)
        )

        return self.data

    def get_features_and_target(self):

        if self.data is None:
            raise ValueError(
                "Dataset must be loaded before extracting features."
            )

        X = self.data.drop(columns=[self.target_column])

        y = self.data[self.target_column]

        return X, y

    def get_numerical_columns(self):

        if self.data is None:
            raise ValueError(
                "Dataset must be loaded first."
            )

        return self.data.select_dtypes(
            include=["int64", "float64"]
        ).columns.tolist()

    def get_categorical_columns(self):

        if self.data is None:
            raise ValueError(
                "Dataset must be loaded first."
            )

        return self.data.select_dtypes(
            include=["object", "category", "bool"]
        ).columns.tolist()

    def dataset_summary(self):

        if self.data is None:
            raise ValueError(
                "Dataset must be loaded first."
            )

        print(f"Dataset: {self.dataset_name}")

        print(f"\nRows: {self.data.shape[0]}")
        print(f"Columns: {self.data.shape[1]}")

        print(
            f"Missing values: "
            f"{self.data.isna().sum().sum()}"
        )

        print(
            f"Target column: "
            f"{self.target_column}"
        )