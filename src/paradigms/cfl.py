from src.federated.strategy_factory import (
    StrategyFactory
)


class CFLParadigm:

    """
    Classical Federated Learning.

    All clients participate
    in every communication round.
    """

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

        runner = (
            StrategyFactory.build(

                strategy=
                self.strategy,

                global_model=
                self.global_model,

                clients=
                self.clients,

                X_test=
                self.X_test,

                y_test=
                self.y_test,

                communication_rounds=
                self.communication_rounds,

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

        return runner.run()