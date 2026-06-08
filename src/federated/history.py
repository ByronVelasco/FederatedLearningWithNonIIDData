import pandas as pd

class FederatedHistory:

    def __init__(self):
        self.history = []

    def add_round(
        self,
        round_number,
        metrics
    ):
        self.history.append(
            {
                "round": round_number,
                **metrics
            }
        )

    def get_history(self):
        return self.history
    
    def to_dataframe(self):

        return pd.DataFrame(
            self.history
        )


    def save_csv(
        self,
        filepath
    ):
        df = self.to_dataframe()
        df.to_csv(
            filepath,
            index=False
        )