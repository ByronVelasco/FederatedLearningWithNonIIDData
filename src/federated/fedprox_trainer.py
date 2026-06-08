from src.federated.weights import (
    copy_model,
    get_model_weights
)

import tensorflow as tf

from tensorflow.keras.optimizers import Adam
from tensorflow.keras.losses import BinaryCrossentropy


class FedProxTrainer:

    """
    Local FedProx training.
    """

    def __init__(
        self,
        global_model,
        batch_size,
        local_epochs,
        learning_rate,
        mu,
        class_weights=None
    ):
        self.global_model = global_model
        self.batch_size = batch_size
        self.local_epochs = local_epochs
        self.learning_rate = learning_rate
        self.mu = mu
        self.class_weights = class_weights

    def train_client(
        self,
        client
    ):
        local_model = copy_model(
            self.global_model
        )
        optimizer = Adam(
            learning_rate=
            self.learning_rate
        )
        loss_fn = (
            BinaryCrossentropy()
        )
        global_weights = [
            tf.identity(w)
            for w in
            local_model.trainable_weights
        ]
        X_train = (
            client.X_train
        )
        y_train = (
            client.y_train.values
            if hasattr(
                client.y_train,
                "values"
            )
            else client.y_train
        )
        dataset = (
            tf.data.Dataset
            .from_tensor_slices(
                (
                    X_train,
                    y_train
                )
            )
            .shuffle(
                len(X_train)
            )
            .batch(
                self.batch_size
            )
        )

        for epoch in range(
            self.local_epochs
        ):
            for (
                X_batch,
                y_batch
            ) in dataset:
                with tf.GradientTape() as tape:
                    y_pred = (
                        local_model(
                            X_batch,
                            training=True
                        )
                    )
                    if self.class_weights:
                        sample_weights = tf.where(
                            tf.equal(
                                y_batch,
                                1
                            ),
                            self.class_weights[1],
                            self.class_weights[0]
                        )
                        classification_loss = (
                            loss_fn(
                                y_batch,
                                y_pred,
                                sample_weight=
                                sample_weights
                            )
                        )
                    else:
                        classification_loss = (
                            loss_fn(
                                y_batch,
                                y_pred
                            )
                        )
                    proximal_term = 0.0

                    for local_w, global_w in zip(
                        local_model.trainable_weights,
                        global_weights
                    ):
                        proximal_term += tf.reduce_sum(
                            tf.square(
                                local_w -
                                global_w
                            )
                        )

                    proximal_term *= (
                        self.mu / 2.0
                    )
                    loss = (
                        classification_loss
                        +
                        proximal_term
                    )

                gradients = tape.gradient(
                    loss,
                    local_model.trainable_weights
                )

                optimizer.apply_gradients(
                    zip(
                        gradients,
                        local_model.trainable_weights
                    )
                )

        return {
            "weights":
                get_model_weights(
                    local_model
                ),

            "model":
                local_model
        }