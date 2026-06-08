from src.experiments.experiment_runner import (
    ExperimentRunner
)

from src.utils.config_loader import (
    load_experiment_config
)


def main():

    config = (
        load_experiment_config()
    )

    runner = (
        ExperimentRunner(

            datasets=
            config[
                "datasets"
            ],

            architectures=
            config[
                "architectures"
            ],

            paradigms=
            config[
                "paradigms"
            ],

            strategies=
            config[
                "strategies"
            ],

            seeds=
            config[
                "seeds"
            ]
        )
    )
    
    results = (
        runner.run()
    )

    print(
        "\nExperiments completed:",
        len(results)
    )


if __name__ == "__main__":
    main()