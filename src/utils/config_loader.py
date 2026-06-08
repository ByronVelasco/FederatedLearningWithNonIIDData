import yaml

from src.utils.paths import CONFIG_DIR

EXPERIMENT_CONFIG_PATH = CONFIG_DIR / "experiment.yaml"


def load_experiment_config():
    
    """
    Load experiment configuration file.
    """

    with open(EXPERIMENT_CONFIG_PATH, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    return config