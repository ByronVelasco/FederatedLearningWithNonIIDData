from pathlib import Path

import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import StandardScaler


class GlobalPreprocessor:
    """
    Global preprocessing pipeline.

    The preprocessing objects are fitted only on the
    global training set and then applied to both
    training and testing partitions.
    """

    def __init__(
        self,
        target_column,
        test_size = 0.20,
        random_state = 42
    ):

        self.target_column = target_column
        self.test_size = test_size
        self.random_state = random_state
        self.numerical_columns = None
        self.categorical_columns = None
        self.preprocessor = None

    def get_scaled_numerical_features(
        self,
        X_train
    ):

        scaler = (
            self.preprocessor
            .named_transformers_["num"]
            .named_steps["scaler"]
        )

        return pd.DataFrame(
            scaler.transform(
                X_train[self.numerical_columns]
            ),
            columns=self.numerical_columns,
            index=X_train.index
    )

    def split_dataset(
        self,
        dataframe
    ):

        X = dataframe.drop(
            columns=[self.target_column]
        )

        y = dataframe[self.target_column]

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=y
        )

        return (
            X_train,
            X_test,
            y_train,
            y_test
        )

    def fit(
        self,
        X_train
    ):

        numerical_columns = X_train.select_dtypes(
            include=["int64", "float64"]
        ).columns.tolist()

        categorical_columns = X_train.select_dtypes(
            include=["object", "category", "bool"]
        ).columns.tolist()
        
        self.numerical_columns = numerical_columns
        self.categorical_columns = categorical_columns

        numeric_pipeline = Pipeline(
            steps=[
                (
                    "scaler",
                    StandardScaler()
                )
            ]
        )

        categorical_pipeline = Pipeline(
            steps=[
                (
                    "encoder",
                    OneHotEncoder(
                        handle_unknown="ignore",
                        sparse_output=False
                    )
                )
            ]
        )

        self.preprocessor = ColumnTransformer(
            transformers=[
                (
                    "num",
                    numeric_pipeline,
                    numerical_columns
                ),
                (
                    "cat",
                    categorical_pipeline,
                    categorical_columns
                )
            ]
        )

        self.preprocessor.fit(X_train)

    def transform(
        self,
        X
    ):

        return self.preprocessor.transform(X)

    def fit_transform(
        self,
        X_train
    ):

        self.fit(X_train)

        return self.transform(X_train)

    def save(
        self,
        output_path
    ):

        Path(output_path).parent.mkdir(
            parents=True,
            exist_ok=True
        )

        joblib.dump(
            self.preprocessor,
            output_path
        )

        print(
            f"Preprocessor saved to: "
            f"{output_path}"
        )