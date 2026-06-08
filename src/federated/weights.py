import numpy as np
from tensorflow.keras.models import clone_model


def get_model_weights(model):

    """
    Returns model weights.
    """

    return model.get_weights()


def set_model_weights(
    model,
    weights
):

    """
    Loads weights into model.
    """

    model.set_weights(weights)


def copy_model(
    model
):

    """
    Creates a copy of a model
    preserving architecture and weights.
    """

    copied_model = clone_model(model)
    copied_model.build(
        model.input_shape
    )

    copied_model.set_weights(
        model.get_weights()
    )

    return copied_model