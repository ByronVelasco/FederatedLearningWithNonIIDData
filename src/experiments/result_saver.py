from pathlib import Path

import json


class ResultSaver:

    @staticmethod
    def save(
        experiment_results,
        paradigm,
        dataset,
        architecture,
        strategy,
        seed
    ):

        output_dir = (
            Path("results")
            / paradigm
            / dataset
            / architecture
            / strategy
            / f"seed_{seed}"
        )

        output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        global_history = (

            experiment_results[
                "global_history"
            ]
            .to_dataframe()
        )

        client_history = (

            experiment_results[
                "client_history"
            ]
            .to_dataframe()
        )

        global_history.to_csv(

            output_dir
            / "global_history.csv",

            index=False
        )

        client_history.to_csv(

            output_dir
            / "client_history.csv",

            index=False
        )

        metadata = {
            
            "paradigm":
                paradigm,

            "dataset":
                dataset,

            "architecture":
                architecture,

            "strategy":
                strategy,

            "seed":
                seed
        }
        
        centralized_metrics = (

            experiment_results[
                "centralized_metrics"
            ]
        )
        
        with open(
            output_dir /
            "centralized_metrics.json",
            "w"
        ) as f:

            json.dump(
                centralized_metrics,
                f,
                indent=4
            )

        with open(
            output_dir
            / "metadata.json",
            "w"
        ) as f:

            json.dump(
                metadata,
                f,
                indent=4
            )

        print(
            f"\nResults saved to:"
            f"\n{output_dir}"
        )