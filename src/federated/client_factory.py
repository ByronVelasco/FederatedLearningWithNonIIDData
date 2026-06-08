from src.federated.client import (
    FederatedClient
)


def build_federated_clients(
    clients_dict
):

    federated_clients = []

    for client_id in clients_dict:

        client = FederatedClient(

            client_id=client_id,

            region_id=clients_dict[
                client_id
            ]["region"],

            X_train=clients_dict[
                client_id
            ]["X_train"],

            X_test=clients_dict[
                client_id
            ]["X_test"],

            y_train=clients_dict[
                client_id
            ]["y_train"],

            y_test=clients_dict[
                client_id
            ]["y_test"]
        )

        federated_clients.append(
            client
        )

    return federated_clients