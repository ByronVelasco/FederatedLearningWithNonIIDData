from src.preparation.dataset_loader import (
    DatasetLoader
)

from src.preparation.preprocessing import (
    GlobalPreprocessor
)

from src.preparation.partitioning import (
    NonIIDPartitioner
)

from src.federated.client_factory import (
    build_federated_clients
)

from src.models.mlp import (
    MLPFactory
)

from src.centralized.trainer import (
    CentralizedTrainer
)

from src.paradigms.paradigm_factory import (
    ParadigmFactory
)

from src.utils.dataset_config_loader import (
    load_dataset_configs
)

from src.utils.model_config_loader import (
    load_model_config
)

from src.utils.class_weights import (
    compute_global_class_weights
)

from src.utils.seeds import (
    set_global_seed
)


class SingleExperiment:
    def __init__(
        self,
        dataset_name,
        architecture_name,
        paradigm_name,
        strategy_name,
        seed
    ):
        self.dataset_name = (
            dataset_name
        )
        self.architecture_name = (
            architecture_name
        )
        self.paradigm_name = (
            paradigm_name
        )
        self.strategy_name = (
            strategy_name
        )
        self.seed = seed

    def run(self):

        print("\n" + "=" * 60)
        print("SINGLE EXPERIMENT")
        print("=" * 60)

        print(
            f"Dataset: {self.dataset_name}"
        )

        print(
            f"Architecture: {self.architecture_name}"
        )
        
        print(
            f"Paradigm: {self.paradigm_name}"
        )

        print(
            f"Strategy: {self.strategy_name}"
        )

        print(
            f"Seed: {self.seed}"
        )

        set_global_seed(
            self.seed
        )

        # ==========================================
        # Load configs
        # ==========================================

        dataset_configs = (
            load_dataset_configs()
        )

        dataset_config = (
            dataset_configs[
                self.dataset_name
            ]
        )

        model_config = (
            load_model_config()
        )

        # ==========================================
        # Load dataset
        # ==========================================

        loader = DatasetLoader(
            dataset_name=
            dataset_config[
                "dataset_name"
            ],
            dataset_path=
            dataset_config[
                "file_path"
            ],
            target_column=
            dataset_config[
                "target_column"
            ]
        )
        data = loader.load()

        # ==========================================
        # Target mapping
        # ==========================================

        if "target_mapping" in dataset_config:
            data = (
                loader.apply_target_mapping(
                    dataset_config[
                        "target_mapping"
                    ]
                )
            )

        # ==========================================
        # Global preprocessing
        # ==========================================

        preprocessor = (
            GlobalPreprocessor(
                target_column=
                dataset_config[
                    "target_column"
                ],
                test_size=0.20,
                random_state=
                self.seed
            )
        )

        (
            X_train,
            X_test,
            y_train,
            y_test

        ) = preprocessor.split_dataset(
            data
        )

        X_train_processed = (
            preprocessor.fit_transform(
                X_train
            )
        )

        X_test_processed = (
            preprocessor.transform(
                X_test
            )
        )
        
        # ==========================================
        # Numerical features for K-Means
        # ==========================================

        X_train_numerical = (
            preprocessor.get_scaled_numerical_features(
                X_train
            )
        )

        # ==========================================
        # K-Means partitioning
        # ==========================================

        partitioner = (
            NonIIDPartitioner(
                n_regions=3,
                random_state=self.seed
            )
        )

        region_labels = (
            partitioner.create_regions(
                X_train_numerical
            )
        )

        partitioner.summarize_regions(
            region_labels
        )

        partitioner.region_class_distribution(
            region_labels,
            y_train.reset_index(
                drop=True
            )
        )

        clients_per_region = {

            0: 3,
            1: 4,
            2: 2
        }

        clients = (
            partitioner.create_clients(
                X_train_processed,
                y_train.reset_index(
                    drop=True
                ),
                region_labels,
                clients_per_region
            )
        )

        clients = (
            partitioner.split_client_data(
                clients,
                test_size=0.20,
                random_state=self.seed
            )
        )

        partitioner.summarize_clients(
            clients
        )

        federated_clients = (
            build_federated_clients(
                clients
            )
        )

        print("\n")
        print("=" * 60)
        print("FEDERATED CLIENT OBJECTS")
        print("=" * 60)

        for client in federated_clients:
            client.summary()

        print("\n")
        print("=" * 60)
        print("GLOBAL SPLIT")
        print("=" * 60)

        print(
            f"Train samples: "
            f"{len(X_train)}"
        )

        print(
            f"Test samples: "
            f"{len(X_test)}"
        )

        print(
            f"Train shape: "
            f"{X_train_processed.shape}"
        )

        print(
            f"Test shape: "
            f"{X_test_processed.shape}"
        )
        
        # ==========================================
        # Model configuration
        # ==========================================

        architecture_config = (
            model_config[
                "architectures"
            ][
                self.architecture_name
            ]
        )

        training_config = (
            model_config[
                "training"
            ]
        )

        learning_rate = (
            training_config[
                "learning_rate"
            ]
        )

        input_dim = (
            federated_clients[0]
            .X_train.shape[1]
        )

        centralized_model = (
            MLPFactory.build_model(
                input_dim=input_dim,
                architecture_config=
                architecture_config,
                learning_rate=
                learning_rate
            )
        )

        federated_model = (
            MLPFactory.build_model(
                input_dim=input_dim,
                architecture_config=
                architecture_config,
                learning_rate=
                learning_rate
            )
        )

        print("\n")
        print("=" * 60)
        print("MODEL SUMMARY")
        print("=" * 60)

        federated_model.summary()

        # ==========================================
        # Class weights
        # ==========================================

        class_weights = None

        if training_config[
            "use_class_weights"
        ]:

            class_weights = (
                compute_global_class_weights(
                    y_train
                )
            )

            print("\n")
            print("=" * 60)
            print("CLASS WEIGHTS")
            print("=" * 60)

            print(class_weights)

        # ==========================================
        # Centralized baseline
        # ==========================================

        trainer = (
            CentralizedTrainer(
                model=
                centralized_model,

                batch_size=
                training_config[
                    "batch_size"
                ],

                epochs=
                training_config[
                    "local_epochs"
                ],

                class_weights=
                class_weights
            )
        )

        print("\n")
        print("=" * 60)
        print("CENTRALIZED TRAINING")
        print("=" * 60)

        trainer.train(
            X_train_processed,
            y_train
        )

        centralized_metrics = (
            trainer.evaluate(
                X_test_processed,
                y_test
            )
        )

        print("\nCentralized metrics:")

        for metric, value in (
            centralized_metrics.items()
        ):

            print(
                f"{metric}: "
                f"{value:.4f}"
            )
            
        # ==========================================
        # Federated strategy
        # ==========================================

        federated_config = (
            model_config[
                "federated"
            ]
        )

        runner = (
            ParadigmFactory.build(

                paradigm=
                self.paradigm_name,

                strategy=
                self.strategy_name,

                global_model=
                federated_model,

                clients=
                federated_clients,

                X_test=
                X_test_processed,

                y_test=
                y_test,

                communication_rounds=
                federated_config[
                    "communication_rounds"
                ],

                batch_size=
                training_config[
                    "batch_size"
                ],

                local_epochs=
                training_config[
                    "local_epochs"
                ],

                learning_rate=
                training_config[
                    "learning_rate"
                ],

                class_weights=
                class_weights,

                mu=
                federated_config[
                    "fedprox_mu"
                ]
            )
        )

        print("\n")
        print("=" * 60)
        print("FEDERATED TRAINING")
        print("=" * 60)

        federated_results = (
            runner.run()
        )

        global_history = (
            federated_results[
                "global_history"
            ]
        )

        client_history = (
            federated_results[
                "client_history"
            ]
        )

        print("\n")
        print("=" * 60)
        print("FEDERATED RESULTS")
        print("=" * 60)

        print(
            "Global History:",
            global_history
            .to_dataframe()
            .shape
        )

        print(
            "Client History:",
            client_history
            .to_dataframe()
            .shape
        )

        return {

            "dataset_config":
                dataset_config,

            "model_config":
                model_config,

            "preprocessor":
                preprocessor,

            "X_train":
                X_train,

            "X_test":
                X_test,

            "y_train":
                y_train,

            "y_test":
                y_test,

            "X_train_processed":
                X_train_processed,

            "X_test_processed":
                X_test_processed,
                
            "region_labels":
                region_labels,

            "clients":
                clients,

            "federated_clients":
                federated_clients,
                
            "training_config":
                training_config,

            "centralized_model":
                centralized_model,

            "federated_model":
                federated_model,

            "class_weights":
                class_weights,

            "centralized_metrics":
                centralized_metrics,
                
            "global_history":
                global_history,

            "client_history":
                client_history
        }
        
        