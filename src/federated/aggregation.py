import numpy as np


def fedavg_aggregate(
    client_weights,
    client_samples
):

    """
    Weighted FedAvg aggregation.

    Parameters
    ----------
    client_weights : list
        List of model weights.

    client_samples : list
        Number of training samples
        used by each client.
    """

    total_samples = sum(
        client_samples
    )

    aggregated_weights = []

    for layer_idx in range(
        len(client_weights[0])
    ):

        weighted_layer = np.zeros_like(
            client_weights[0][layer_idx]
        )

        for weights, n_samples in zip(
            client_weights,
            client_samples

        ):

            weighted_layer += (
                weights[layer_idx]
                * (n_samples / total_samples)
            )

        aggregated_weights.append(
            weighted_layer
        )

    return aggregated_weights