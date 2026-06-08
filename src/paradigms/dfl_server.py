from src.paradigms.dfl_topology import (
    DFLTopology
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

from src.federated.aggregation import (
    fedavg_aggregate
)


class DFLServer:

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

        self.topology = (
            DFLTopology(
                clients,
                seed=42
            )
        )

        self.client_models = {
            client.client_id:
            copy_model(
                self.global_model
            )
            for client in clients
        }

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

                mu=
                self.mu,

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

        trained_weights = {}
        local_models = []

        # ==================================
        # Local training
        # ==================================

        for client in self.clients:

            client_model = (
                self.client_models[
                    client.client_id
                ]
            )

            trainer = (
                self._build_trainer(
                    client_model
                )
            )

            result = (
                trainer.train_client(
                    client
                )
            )

            trained_weights[
                client.client_id
            ] = result[
                "weights"
            ]

        # ==================================
        # Neighbor aggregation
        # ==================================

        new_weights = {}

        for client in self.clients:
            client_id = (
                client.client_id
            )

            neighbor_ids = (
                self.topology
                .get_neighbors(
                    client_id
                )
            )

            weights_list = [
                trained_weights[
                    client_id
                ]
            ]

            samples_list = [
                len(
                    client.y_train
                )
            ]

            for neighbor_id in neighbor_ids:
                neighbor_client = next(
                    c
                    for c in self.clients
                    if c.client_id
                    ==
                    neighbor_id
                )

                weights_list.append(
                    trained_weights[
                        neighbor_id
                    ]
                )

                samples_list.append(
                    len(
                        neighbor_client
                        .y_train
                    )
                )

            aggregated = (
                fedavg_aggregate(
                    weights_list,
                    samples_list
                )
            )

            new_weights[
                client_id
            ] = aggregated

        # ==================================
        # Update client models
        # ==================================

        for client in self.clients:
            client_id = (
                client.client_id
            )
            set_model_weights(
                self.client_models[
                    client_id
                ],
                new_weights[
                    client_id
                ]
            )
            local_models.append(
                self.client_models[
                    client_id
                ]
            )

        # ==================================
        # Pseudo global model
        # ==================================

        all_weights = [
            get_model_weights(
                model
            )
            for model
            in self.client_models
            .values()
        ]

        all_samples = [
            len(client.y_train)
            for client
            in self.clients
        ]
        pseudo_global_weights = (
            fedavg_aggregate(
                all_weights,
                all_samples
            )
        )
        set_model_weights(
            self.global_model,
            pseudo_global_weights
        )

        return {

            "global_model":
                self.global_model,

            "local_models":
                local_models
        }