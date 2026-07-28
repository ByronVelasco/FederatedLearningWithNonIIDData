from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.layers import Input
from tensorflow.keras.layers import Dropout
from tensorflow.keras.optimizers import Adam

class MLPFactory:

    """
    Builds MLP architectures from YAML
    configuration.
    """

    @staticmethod
    def build_model(
        input_dim,
        architecture_config,
        learning_rate
    ):

        model = Sequential()
        hidden_layers = (architecture_config["hidden_layers"])
        activation = architecture_config["activation"]
        dropout = architecture_config["dropout"]

        #####################################
        # First hidden layer
        #####################################

        model.add(Input(shape=(input_dim,)))
        
        model.add(
            Dense(
                hidden_layers[0],
                activation=activation,
            )
        )

        if dropout > 0:
            model.add(Dropout(dropout))

        #####################################
        # Remaining hidden layers
        #####################################

        for units in hidden_layers[1:]:

            model.add(
                Dense(
                    units,
                    activation=activation
                )
            )

            if dropout > 0:
                model.add(Dropout(dropout))

        #####################################
        # Output layer
        #####################################

        model.add(
            Dense(
                1,
                activation="sigmoid"
            )
        )

        model.compile(
            optimizer=Adam(learning_rate=learning_rate),
            loss="binary_crossentropy",
            metrics=["accuracy"]
        )

        return model