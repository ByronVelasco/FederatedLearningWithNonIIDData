from src.federated.weights import (
    get_model_weights,
    set_model_weights
)

from src.federated.aggregation import (
    fedavg_aggregate
)

from src.federated.fedprox_trainer import (
    FedProxTrainer
)


class FederatedServer:

    def __init__(
        self,
        global_model,
        clients,
        batch_size,
        local_epochs,
        learning_rate,
        mu,
        class_weights=None
    ):
        self.global_model = global_model
        self.clients = clients
        self.batch_size = batch_size
        self.local_epochs = local_epochs
        self.learning_rate = learning_rate
        self.mu = mu
        self.class_weights = class_weights

    def run_round(self):
        trainer = (
            FedProxTrainer(
                global_model=
                self.global_model,
                batch_size=
                self.batch_size,
                local_epochs=
                self.local_epochs,
                learning_rate=
                self.learning_rate,
                mu=self.mu,
                class_weights=
                self.class_weights
            )
        )

        client_weights = []
        client_samples = []
        local_models = []

        for client in self.clients:
            client_result = (
                trainer.train_client(
                    client
                )
            )

            client_weights.append(
                client_result["weights"]
            )

            client_samples.append(
                len(
                    client.y_train
                )
            )
            
            local_models.append(
                client_result["model"]
            )

        aggregated_weights = (
            fedavg_aggregate(
                client_weights,
                client_samples
            )
        )

        set_model_weights(
            self.global_model,
            aggregated_weights
        )

        return {
            "global_model":
                self.global_model,

            "local_models":
                local_models
        }