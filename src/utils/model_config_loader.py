import yaml

from src.utils.paths import CONFIG_DIR


MODEL_CONFIG_PATH = CONFIG_DIR / "model.yaml"


def load_model_config():

    with open(
        MODEL_CONFIG_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        config = yaml.safe_load(file)

    return config