from pathlib import Path

import pandas as pd

from scipy.stats import friedmanchisquare

# ============================================================
# LOAD DATA
# ============================================================

DATA_PATH = (
    Path("results")
    / "analysis_data"
    / "master_final_results.csv"
)

df = pd.read_csv(DATA_PATH)

# ============================================================
# BALANCED DESIGN
# ============================================================
# Only FedAvg and FedProx
# because DFL has no FedNova experiments
# ============================================================

df = df[
    df["aggregation"].isin(
        ["fedavg", "fedprox"]
    )
].copy()

# ============================================================
# FRIEDMAN TEST PER DATASET
# ============================================================

all_results = []

for dataset_name in ["smoking", "kidney"]:

    dataset_df = df[
        df["dataset"] == dataset_name
    ].copy()

    # ========================================================
    # CREATE BLOCKS
    # ========================================================

    pivot = (
        dataset_df
        .pivot_table(
            index=[
                "architecture",
                "aggregation",
                "seed"
            ],
            columns="paradigm",
            values="f2_score"
        )
    )

    # ========================================================
    # REMOVE INCOMPLETE BLOCKS
    # ========================================================

    pivot = pivot.dropna()

    # ========================================================
    # EXTRACT GROUPS
    # ========================================================

    cfl = pivot["cfl"]
    sdfl = pivot["sdfl"]
    dfl = pivot["dfl"]
    hfl = pivot["hfl"]

    # ========================================================
    # FRIEDMAN TEST
    # ========================================================

    statistic, p_value = friedmanchisquare(
        cfl,
        sdfl,
        dfl,
        hfl
    )

    # ========================================================
    # KENDALL'S W
    # ========================================================

    n_blocks = len(pivot)

    k = 4

    kendalls_w = statistic / (
        n_blocks * (k - 1)
    )

    # ========================================================
    # STORE RESULTS
    # ========================================================

    all_results.append(
        {
            "dataset": dataset_name,
            "metric": "f2_score",
            "blocks": n_blocks,
            "friedman_statistic": statistic,
            "p_value": p_value,
            "kendalls_w": kendalls_w,
        }
    )

    print(f"\nDataset: {dataset_name}")
    print(f"Blocks: {n_blocks}")
    print(f"Statistic: {statistic:.6f}")
    print(f"p-value: {p_value:.6e}")
    print(f"Kendall's W: {kendalls_w:.6f}")

results = pd.DataFrame(all_results)

# ============================================================
# SAVE
# ============================================================

output_dir = (
    Path("results")
    / "analysis"
)

output_dir.mkdir(
    exist_ok=True
)

results.to_csv(
    output_dir
    / "friedman_f2score_results.csv",
    index=False
)

with open(
    output_dir
    / "friedman_f2score.txt",
    "w"
) as f:

    for _, row in results.iterrows():

        f.write(
            f"Dataset: {row['dataset']}\n"
        )

        f.write(
            f"Blocks: {row['blocks']}\n"
        )

        f.write(
            f"Friedman statistic: "
            f"{row['friedman_statistic']:.6f}\n"
        )

        f.write(
            f"p-value: "
            f"{row['p_value']:.6e}\n"
        )

        f.write(
            f"Kendall's W: "
            f"{row['kendalls_w']:.6f}\n"
        )

        f.write("\n")