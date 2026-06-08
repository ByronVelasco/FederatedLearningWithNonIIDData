from src.federated.fedavg_runner import (
    FedAvgRunner
)

from src.federated.fedprox_runner import (
    FedProxRunner
)

from src.federated.fednova_runner import (
    FedNovaRunner
)


class StrategyFactory:

    @staticmethod
    def build(
        strategy,
        global_model,
        clients,
        X_test,
        y_test,
        communication_rounds,
        batch_size,
        local_epochs,
        learning_rate,
        class_weights,
        mu=None
    ):
        strategy = (
            strategy.lower()
        )
        if strategy == "fedavg":
            return FedAvgRunner(

                global_model=
                global_model,

                clients=
                clients,

                X_test=
                X_test,

                y_test=
                y_test,

                communication_rounds=
                communication_rounds,

                batch_size=
                batch_size,

                local_epochs=
                local_epochs,

                learning_rate=
                learning_rate,

                class_weights=
                class_weights
            )

        elif strategy == "fedprox":
            return FedProxRunner(

                global_model=
                global_model,

                clients=
                clients,

                X_test=
                X_test,

                y_test=
                y_test,

                communication_rounds=
                communication_rounds,

                batch_size=
                batch_size,

                local_epochs=
                local_epochs,

                learning_rate=
                learning_rate,

                mu=
                mu,

                class_weights=
                class_weights
            )
            
        elif strategy == "fednova":
            return FedNovaRunner(

                global_model=
                global_model,

                clients=
                clients,

                X_test=
                X_test,

                y_test=
                y_test,

                communication_rounds=
                communication_rounds,

                batch_size=
                batch_size,

                local_epochs=
                local_epochs,

                learning_rate=
                learning_rate,

                class_weights=
                class_weights
            )

        else:

            raise ValueError(

                f"Unknown strategy: "
                f"{strategy}"
            )