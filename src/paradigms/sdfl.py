from src.paradigms.sdfl_server import (
    SDFLServer
)

from src.federated.history import (
    FederatedHistory
)

from src.metrics.classification_metrics import (
    evaluate_binary_classifier
)

from src.federated.client_history import (
    ClientHistory
)


class SDFLParadigm:

    def __init__(
        self,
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
        self.strategy = strategy
        self.global_model = global_model
        self.clients = clients
        self.X_test = X_test
        self.y_test = y_test
        
        self.communication_rounds = (
            communication_rounds
        )

        self.batch_size = batch_size

        self.local_epochs = (
            local_epochs
        )

        self.learning_rate = (
            learning_rate
        )

        self.class_weights = (
            class_weights
        )

        self.mu = mu

    def run(self):

        history = (
            FederatedHistory()
        )

        client_history = (
            ClientHistory()
        )

        server = (
            SDFLServer(

                strategy=
                self.strategy,

                global_model=
                self.global_model,

                clients=
                self.clients,

                batch_size=
                self.batch_size,

                local_epochs=
                self.local_epochs,

                learning_rate=
                self.learning_rate,

                class_weights=
                self.class_weights,

                mu=
                self.mu
            )
        )

        for round_number in range(
            1,
            self.communication_rounds + 1
        ):

            print(
                f"\nRound "
                f"{round_number}/"
                f"{self.communication_rounds}"
            )

            server_result = (
                server.run_round()
            )

            local_models = (
                server_result[
                    "local_models"
                ]
            )

            selected_clients = (
                server_result[
                    "selected_clients"
                ]
            )

            y_prob = (
                self.global_model.predict(
                    self.X_test,
                    verbose=0
                )
                .ravel()
            )

            y_pred = (
                y_prob >= 0.5
            ).astype(int)

            metrics = (
                evaluate_binary_classifier(
                    self.y_test,
                    y_pred,
                    y_prob
                )
            )

            history.add_round(
                round_number,
                metrics
            )

            for client, model in zip(
                selected_clients,
                local_models
            ):

                y_prob_client = (
                    model.predict(
                        client.X_test,
                        verbose=0
                    )
                    .ravel()
                )

                y_pred_client = (
                    y_prob_client >= 0.5
                ).astype(int)

                metrics_client = (
                    evaluate_binary_classifier(
                        client.y_test,
                        y_pred_client,
                        y_prob_client
                    )
                )

                client_history.add_record(

                    {

                        "round":
                            round_number,

                        "client_id":
                            client.client_id,

                        "region":
                            client.region_id,

                        **metrics_client
                    }
                )

            print(
                f"ROC-AUC={metrics['roc_auc']:.4f} | "
                f"PR-AUC={metrics['pr_auc']:.4f} | "
                f"Recall={metrics['recall']:.4f} | "
                f"F2={metrics['f2_score']:.4f} | "
                f"BalAcc={metrics['balanced_accuracy']:.4f}"
            )

        return {

            "global_history":
                history,

            "client_history":
                client_history
        }