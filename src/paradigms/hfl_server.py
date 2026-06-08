from collections import defaultdict

from src.federated.weights import (
    get_model_weights,
    set_model_weights
)

from src.federated.aggregation import (
    fedavg_aggregate
)

from src.federated.fednova_aggregation import (
    fednova_aggregate
)

from src.federated.client_trainer import (
    FederatedClientTrainer
)

from src.federated.fedprox_trainer import (
    FedProxTrainer
)

from src.federated.weights import (
    copy_model,
    get_model_weights,
    set_model_weights
)


class HFLServer:

    def __init__(
        self,
        strategy,
        global_model,
        clients,
        batch_size,
        local_epochs,
        learning_rate,
        class_weights=None,
        mu=None
    ):
        self.strategy = strategy
        self.global_model = global_model
        self.clients = clients
        self.batch_size = batch_size
        self.local_epochs = local_epochs
        self.learning_rate = learning_rate
        self.class_weights = class_weights
        self.mu = mu
        self.local_aggregation_rounds = 2

    def _group_clients_by_region(self):

        regions = defaultdict(list)

        for client in self.clients:

            regions[
                client.region_id
            ].append(client)

        return regions

    def _build_trainer(
        self,
        model
    ):

        if self.strategy == "fedprox":

            return FedProxTrainer(

                global_model=
                model,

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

        return FederatedClientTrainer(

            global_model=
            model,

            batch_size=
            self.batch_size,

            local_epochs=
            self.local_epochs,

            learning_rate=
            self.learning_rate,

            class_weights=
            self.class_weights
        )

    def run_round(self):

        regions = (
            self._group_clients_by_region()
        )

        regional_weights = []
        regional_samples = []
        local_models = []

        for region_id, region_clients in regions.items():

            regional_model = (
                copy_model(
                    self.global_model
                )
            )

            for _ in range(
                self.local_aggregation_rounds
            ):

                trainer = (
                    self._build_trainer(
                        regional_model
                    )
                )

                client_weights = []
                client_samples = []
                region_local_models = []

                for client in region_clients:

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

                    client_samples.append(
                        len(
                            client.y_train
                        )
                    )

                    region_local_models.append(
                        client_result[
                            "model"
                        ]
                    )

                aggregated_region = (
                    fedavg_aggregate(
                        client_weights,
                        client_samples
                    )
                )

                set_model_weights(
                    regional_model,
                    aggregated_region
                )

            local_models.extend(
                region_local_models
            )

            regional_weights.append(
                get_model_weights(
                    regional_model
                )
            )

            region_samples = sum(
                len(client.y_train)
                for client in region_clients
            )

            regional_samples.append(
                region_samples
            )

        if self.strategy == "fednova":

            global_weights = (
                get_model_weights(
                    self.global_model
                )
            )

            regional_taus = [
                self.local_epochs
                for _ in regional_weights
            ]

            aggregated_global = (
                fednova_aggregate(

                    global_weights=
                    global_weights,

                    client_weights=
                    regional_weights,

                    client_samples=
                    regional_samples,

                    client_taus=
                    regional_taus
                )
            )

        else:

            aggregated_global = (
                fedavg_aggregate(
                    regional_weights,
                    regional_samples
                )
            )

        set_model_weights(
            self.global_model,
            aggregated_global
        )

        return {

            "global_model":
                self.global_model,

            "local_models":
                local_models
        }