from pathlib import Path

from src.experiments.single_experiment import (
    SingleExperiment
)

from src.experiments.result_saver import (
    ResultSaver
)


class ExperimentRunner:

    def __init__(
        self,
        datasets,
        architectures,
        paradigms,
        strategies,
        seeds
    ):
        self.datasets = datasets
        self.architectures = architectures
        self.paradigms = paradigms
        self.strategies = strategies
        self.seeds = seeds

    def run(self):
        all_results = []
        total_runs = (
            
            len(self.datasets)

            *

            len(self.architectures)

            *
            
            len(self.paradigms)
            
            *

            len(self.strategies)

            *

            len(self.seeds)
        )

        run_counter = 0

        for dataset in self.datasets:

            for architecture in self.architectures:
                
                for paradigm in self.paradigms:

                    for strategy in self.strategies:

                        for seed in self.seeds:

                            run_counter += 1

                            print("\n")
                            print("=" * 80)

                            print(
                                f"EXPERIMENT "
                                f"{run_counter}/"
                                f"{total_runs}"
                            )

                            print("=" * 80)

                            experiment = (
                                SingleExperiment(

                                    dataset_name=
                                    dataset,

                                    architecture_name=
                                    architecture,
                                    
                                    paradigm_name=
                                    paradigm,

                                    strategy_name=
                                    strategy,

                                    seed=
                                    seed
                                )
                            )

                            try:

                                results = (
                                    experiment.run()
                                )

                                ResultSaver.save(

                                    experiment_results=
                                    results,
                                    
                                    paradigm=
                                    paradigm,

                                    dataset=
                                    dataset,

                                    architecture=
                                    architecture,

                                    strategy=
                                    strategy,

                                    seed=
                                    seed
                                )

                                all_results.append(
                                    results
                                )

                            except Exception as e:

                                print("\n")
                                print("=" * 80)
                                print("EXPERIMENT FAILED")
                                print("=" * 80)
                                
                                print(
                                    f"Paradigm: {paradigm}"
                                )

                                print(
                                    f"Dataset: {dataset}"
                                )

                                print(
                                    f"Architecture: {architecture}"
                                )

                                print(
                                    f"Strategy: {strategy}"
                                )

                                print(
                                    f"Seed: {seed}"
                                )

                                print(
                                    f"Error: {e}"
                                )
                                
                                error_dir = Path(
                                    "results"
                                )

                                error_dir.mkdir(
                                    exist_ok=True
                                )

                                with open(

                                    error_dir /
                                    "error_log.txt",

                                    "a",

                                    encoding="utf-8"

                                ) as f:

                                    f.write(

                                        f"\n"
                                        f"Dataset={dataset} | "
                                        f"Architecture={architecture} | "
                                        f"Paradigm={paradigm} | "
                                        f"Strategy={strategy} | "
                                        f"Seed={seed}\n"

                                        f"Error={str(e)}\n"

                                        f"{'-'*80}\n"
                                    )

        return all_results