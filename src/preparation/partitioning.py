import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.cluster import KMeans


class NonIIDPartitioner:

    """
    K-Means based non-IID partitioning.
    """

    def __init__(
        self,
        n_regions = 3,
        random_state = 42
    ):

        self.n_regions = n_regions
        self.random_state = random_state
        self.kmeans = None

    def create_regions(
        self,
        X_numerical_scaled
    ):

        self.kmeans = KMeans(
            n_clusters=self.n_regions,
            random_state=self.random_state,
            n_init=10
        )

        region_labels = self.kmeans.fit_predict(
            X_numerical_scaled
        )

        return region_labels
    
    def region_class_distribution(
        self,
        region_labels,
        y_train
    ):

        print("\n" + "=" * 60)
        print("CLASS DISTRIBUTION BY REGION")
        print("=" * 60)

        regions = np.unique(region_labels)

        for region in regions:

            mask = region_labels == region

            print(f"\nRegion {region}")

            print(
                y_train[mask]
                .value_counts()
                .sort_index()
            )

    def summarize_regions(
        self,
        region_labels
    ):

        unique, counts = np.unique(
            region_labels,
            return_counts=True
        )

        print("\nREGION SUMMARY")

        for region, count in zip(
            unique,
            counts
        ):

            print(
                f"Region {region}: "
                f"{count} samples"
            )
            
    def create_clients(
        self,
        X_processed,
        y,
        region_labels,
        clients_per_region,
        minimum_fraction=0.15
    ):

        clients = {}
        global_client_id = 0
        unique_regions = np.unique(region_labels)
        
        rng = np.random.default_rng(
            self.random_state
        )

        for region in unique_regions:
            region_mask = region_labels == region
            X_region = X_processed[region_mask]
            y_region = y[region_mask]
            n_samples = len(X_region)
            n_clients = clients_per_region[region]

            # Minimum allocation
            minimum_samples = int(
                n_samples * minimum_fraction
            )

            client_sizes = [
                minimum_samples
            ] * n_clients

            allocated = sum(client_sizes)

            remaining = (
                n_samples - allocated
            )

            # Random allocation of remaining samples

            for i in range(n_clients - 1):
                if remaining <= 0:
                    break

                extra = rng.integers(
                    0,
                    remaining + 1
                )

                client_sizes[i] += extra
                remaining -= extra

            # Last client receives all remaining samples

            client_sizes[-1] += remaining

            # Shuffle region indices

            indices = np.arange(
                n_samples
            )

            rng.shuffle(indices)

            # Assign samples

            start_idx = 0

            for size in client_sizes:
                
                end_idx = (
                    start_idx + size
                )
                
                client_idx = indices[
                    start_idx:end_idx
                ]

                clients[
                    global_client_id
                ] = {

                    "region": int(region),
                    "X": X_region[
                        client_idx
                    ],
                    "y": y_region.iloc[
                        client_idx
                    ].reset_index(
                        drop=True
                    )
                }

                global_client_id += 1
                start_idx = end_idx

        return clients
    
    def split_client_data(
        self,
        clients,
        test_size=0.20,
        random_state=42
    ):

        for client_id in clients:
            X = clients[client_id]["X"]
            y = clients[client_id]["y"]
            (
                X_train,
                X_test,
                y_train,
                y_test
            ) = train_test_split(
                X,
                y,
                test_size=test_size,
                random_state=random_state,
                stratify=y
            )

            clients[client_id]["X_train"] = X_train
            clients[client_id]["X_test"] = X_test
            clients[client_id]["y_train"] = y_train
            clients[client_id]["y_test"] = y_test

        return clients
    
    def summarize_clients(
        self,
        clients
    ):

        print("\n" + "=" * 60)
        print("CLIENT SUMMARY")
        print("=" * 60)

        total_samples = 0

        for client_id in clients:

            region = clients[
                client_id
            ]["region"]

            n_samples = len(
                clients[client_id]["y"]
            )

            total_samples += n_samples

            print(
                f"Client {client_id:2d} | "
                f"Region {region} | "
                f"Samples: {n_samples}"
            )

        print("\nTotal samples:", total_samples)