from pathlib import Path
import pandas as pd
import json

# ============================================================
# CONFIGURATION
# ============================================================

RESULTS_DIR = Path("results")

# ============================================================
# MASTER DATASETS
# ============================================================

final_results = []
global_history = []
client_history = []

# ============================================================
# DIRECTORY TRAVERSAL
# ============================================================

for paradigm_dir in RESULTS_DIR.iterdir():

    if not paradigm_dir.is_dir():
        continue

    paradigm = paradigm_dir.name

    for dataset_dir in paradigm_dir.iterdir():

        if not dataset_dir.is_dir():
            continue

        dataset = dataset_dir.name

        for architecture_dir in dataset_dir.iterdir():

            if not architecture_dir.is_dir():
                continue

            architecture = architecture_dir.name

            for aggregation_dir in architecture_dir.iterdir():

                if not aggregation_dir.is_dir():
                    continue

                aggregation = aggregation_dir.name

                for seed_dir in aggregation_dir.iterdir():

                    if not seed_dir.is_dir():
                        continue

                    seed = seed_dir.name.replace("seed_", "")

                    # ====================================================
                    # FILES
                    # ====================================================

                    centralized_file = (
                        seed_dir / "centralized_metrics.json"
                    )

                    global_file = (
                        seed_dir / "global_history.csv"
                    )

                    client_file = (
                        seed_dir / "client_history.csv"
                    )

                    if (
                        not centralized_file.exists()
                        or not global_file.exists()
                        or not client_file.exists()
                    ):
                        print(
                            f"Missing files in {seed_dir}"
                        )
                        continue

                    # ====================================================
                    # CENTRALIZED BASELINE
                    # ====================================================

                    with open(
                        centralized_file,
                        "r"
                    ) as f:

                        centralized = json.load(f)

                    # ====================================================
                    # GLOBAL HISTORY
                    # ====================================================

                    global_df = pd.read_csv(
                        global_file
                    )

                    global_df["paradigm"] = paradigm
                    global_df["dataset"] = dataset
                    global_df["architecture"] = architecture
                    global_df["aggregation"] = aggregation
                    global_df["seed"] = seed

                    global_history.append(
                        global_df
                    )

                    # ====================================================
                    # FINAL FEDERATED RESULT
                    # ====================================================

                    final_row = (
                        global_df
                        .sort_values("round")
                        .iloc[-1]
                    )

                    final_results.append(
                        {
                            # configuration

                            "paradigm": paradigm,
                            "dataset": dataset,
                            "architecture": architecture,
                            "aggregation": aggregation,
                            "seed": seed,

                            # federated metrics

                            "roc_auc":
                                final_row["roc_auc"],

                            "pr_auc":
                                final_row["pr_auc"],

                            "recall":
                                final_row["recall"],

                            "f2_score":
                                final_row["f2_score"],

                            "balanced_accuracy":
                                final_row["balanced_accuracy"],

                            # centralized baseline

                            "centralized_roc_auc":
                                centralized["roc_auc"],

                            "centralized_pr_auc":
                                centralized["pr_auc"],

                            "centralized_recall":
                                centralized["recall"],

                            "centralized_f2_score":
                                centralized["f2_score"],

                            "centralized_balanced_accuracy":
                                centralized[
                                    "balanced_accuracy"
                                ],
                        }
                    )

                    # ====================================================
                    # CLIENT HISTORY
                    # ====================================================

                    client_df = pd.read_csv(
                        client_file
                    )

                    client_df["paradigm"] = paradigm
                    client_df["dataset"] = dataset
                    client_df["architecture"] = architecture
                    client_df["aggregation"] = aggregation
                    client_df["seed"] = seed

                    client_history.append(
                        client_df
                    )

# ============================================================
# BUILD DATAFRAMES
# ============================================================

final_results_df = pd.DataFrame(
    final_results
)

global_history_df = pd.concat(
    global_history,
    ignore_index=True
)

client_history_df = pd.concat(
    client_history,
    ignore_index=True
)

# ============================================================
# PERFORMANCE DIFFERENCES
# ============================================================

final_results_df["delta_roc_auc"] = (
    final_results_df["roc_auc"]
    - final_results_df["centralized_roc_auc"]
)

final_results_df["delta_pr_auc"] = (
    final_results_df["pr_auc"]
    - final_results_df["centralized_pr_auc"]
)

final_results_df["delta_recall"] = (
    final_results_df["recall"]
    - final_results_df["centralized_recall"]
)

final_results_df["delta_f2_score"] = (
    final_results_df["f2_score"]
    - final_results_df["centralized_f2_score"]
)

final_results_df["delta_balanced_accuracy"] = (
    final_results_df["balanced_accuracy"]
    - final_results_df[
        "centralized_balanced_accuracy"
    ]
)

# ============================================================
# OUTPUT DIRECTORY
# ============================================================

output_dir = Path(
    "results/analysis_data"
)

output_dir.mkdir(
    exist_ok=True
)

# ============================================================
# SAVE DATASETS
# ============================================================

final_results_df.to_csv(
    output_dir / "master_final_results.csv",
    index=False
)

global_history_df.to_csv(
    output_dir / "master_global_history.csv",
    index=False
)

client_history_df.to_csv(
    output_dir / "master_client_history.csv",
    index=False
)

# ============================================================
# SUMMARY
# ============================================================

print("\nMaster datasets created successfully.\n")

print(
    "master_final_results:",
    final_results_df.shape
)

print(
    "master_global_history:",
    global_history_df.shape
)

print(
    "master_client_history:",
    client_history_df.shape
)