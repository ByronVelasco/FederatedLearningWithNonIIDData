from src.experiments.single_experiment import SingleExperiment
from src.experiments.result_saver import ResultSaver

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
                            print(f"EXPERIMENT {run_counter}/{total_runs}")
                            print("=" * 80)

                            experiment = SingleExperiment(
                                dataset_name = dataset,
                                architecture_name = architecture,
                                paradigm_name = paradigm,
                                strategy_name = strategy,
                                seed = seed
                            )

                            try:

                                results = experiment.run()

                                ResultSaver.save(
                                    experiment_results=results,
                                    paradigm=paradigm,
                                    dataset=dataset,
                                    architecture=architecture,
                                    strategy=strategy,
                                    seed=seed
                                )

                                all_results.append(results)

                            except Exception as e:
                                
                                pass

        return all_results