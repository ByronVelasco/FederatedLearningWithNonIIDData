from math import ceil

from src.federated.weights import (
    get_model_weights,
    set_model_weights
)

from src.federated.fednova_aggregation import (
    fednova_aggregate
)

from src.federated.client_trainer import (
    FederatedClientTrainer
)


class FedNovaServer:

    def __init__(
        self,
        global_model,
        clients,
        batch_size,
        local_epochs,
        learning_rate,
        class_weights=None
    ):
        self.global_model = global_model
        self.clients = clients
        self.batch_size = batch_size
        self.local_epochs = local_epochs
        self.learning_rate = learning_rate
        self.class_weights = class_weights

    def run_round(self):
        
        trainer = (
            FederatedClientTrainer(

                global_model=
                self.global_model,

                batch_size=
                self.batch_size,

                local_epochs=
                self.local_epochs,

                learning_rate=
                self.learning_rate,

                class_weights=
                self.class_weights
            )
        )

        global_weights = (
            get_model_weights(
                self.global_model
            )
        )

        client_weights = []
        client_samples = []
        client_taus = []
        local_models = []

        for client in self.clients:
            
            client_result = (
                trainer.train_client(
                    client
                )
            )

            client_weights.append(
                client_result[
                    "weights"
                ]
            )

            n_samples = (
                client.train_samples()
            )

            client_samples.append(
                n_samples
            )

            tau = (

                self.local_epochs

                *

                ceil(
                    n_samples
                    /
                    self.batch_size
                )
            )

            client_taus.append(
                tau
            )

            local_models.append(
                client_result[
                    "model"
                ]
            )

        aggregated_weights = (

            fednova_aggregate(

                global_weights=
                global_weights,

                client_weights=
                client_weights,

                client_samples=
                client_samples,

                client_taus=
                client_taus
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