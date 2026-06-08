import numpy as np


def fednova_aggregate(
    global_weights,
    client_weights,
    client_samples,
    client_taus
):
    total_samples = (
        sum(client_samples)
    )

    aggregated = []

    for layer_idx in range(
        len(global_weights)
    ):

        global_layer = (
            global_weights[
                layer_idx
            ]
        )

        update = np.zeros_like(
            global_layer
        )

        for (
            local_weights,
            n_samples,
            tau
        ) in zip(
            client_weights,
            client_samples,
            client_taus
        ):

            delta = (
                
                local_weights[
                    layer_idx
                ]

                -

                global_layer
            )

            update += (

                (n_samples /
                 total_samples)

                *

                (delta /
                 tau)
            )

        aggregated.append(

            global_layer

            +

            update
        )

    return aggregated