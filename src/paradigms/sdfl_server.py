from math import ceil

from src.federated.server import (
    FederatedServer
)

from src.federated.fedprox_server import (
    FederatedServer as FedProxServer
)

from src.federated.fednova_server import (
    FedNovaServer
)


class SDFLServer:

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
        self.current_position = 0
        self.clients_per_round = (
            ceil(
                len(clients) * 0.50
            )
        )

    def _select_clients(self):

        selected_clients = []

        n_clients = len(
            self.clients
        )

        for i in range(
            self.clients_per_round
        ):

            index = (

                self.current_position

                + i

            ) % n_clients

            selected_clients.append(
                self.clients[index]
            )

        self.current_position = (
            self.current_position
            + self.clients_per_round
        ) % n_clients

        return selected_clients

    def _build_server(
        self,
        selected_clients
    ):

        if self.strategy == "fedavg":

            return FederatedServer(

                global_model=
                self.global_model,

                clients=
                selected_clients,

                batch_size=
                self.batch_size,

                local_epochs=
                self.local_epochs,

                learning_rate=
                self.learning_rate,

                class_weights=
                self.class_weights
            )

        elif self.strategy == "fedprox":

            return FedProxServer(

                global_model=
                self.global_model,

                clients=
                selected_clients,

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

        elif self.strategy == "fednova":

            return FedNovaServer(

                global_model=
                self.global_model,

                clients=
                selected_clients,

                batch_size=
                self.batch_size,

                local_epochs=
                self.local_epochs,

                learning_rate=
                self.learning_rate,

                class_weights=
                self.class_weights
            )

        raise ValueError(
            f"Unknown strategy: "
            f"{self.strategy}"
        )

    def run_round(self):

        selected_clients = (
            self._select_clients()
        )

        server = (
            self._build_server(
                selected_clients
            )
        )

        server_result = (
            server.run_round()
        )

        server_result[
            "selected_clients"
        ] = selected_clients

        return server_result