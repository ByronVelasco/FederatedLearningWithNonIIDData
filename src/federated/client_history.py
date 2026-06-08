import pandas as pd


class ClientHistory:

    def __init__(self):
        self.history = []

    def add_record(
        self,
        record
    ):
        self.history.append(
            record
        )

    def to_dataframe(self):
        return pd.DataFrame(
            self.history
        )

    def save_csv(
        self,
        filepath

    ):
        self.to_dataframe().to_csv(
            filepath,
            index=False
        )