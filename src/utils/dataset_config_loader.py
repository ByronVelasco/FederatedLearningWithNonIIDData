import yaml

from src.utils.paths import CONFIG_DIR


DATASET_CONFIG_PATH = CONFIG_DIR / "datasets.yaml"


def load_dataset_configs():

    with open(
        DATASET_CONFIG_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        config = yaml.safe_load(file)

    return config