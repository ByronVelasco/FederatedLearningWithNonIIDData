import os
import random
import numpy as np
import tensorflow as tf


def set_global_seed(seed):
    
    """
    Set seed for reproducibility.
    """

    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    print(f"Global seed fixed to {seed}")