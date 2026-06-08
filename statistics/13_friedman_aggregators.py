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
# ONLY PARADIGMS WITH ALL AGGREGATORS
# ============================================================

df = df[
    df["paradigm"].isin(
        ["cfl", "sdfl", "hfl"]
    )
].copy()

# ============================================================
# RESULTS
# ============================================================

all_results = []

for dataset_name in ["smoking", "kidney"]:

    dataset_df = df[
        df["dataset"] == dataset_name
    ]

    pivot = (
        dataset_df
        .pivot_table(
            index=[
                "paradigm",
                "architecture",
                "seed"
            ],
            columns="aggregation",
            values="recall"
        )
        .dropna()
    )

    fedavg = pivot["fedavg"]
    fedprox = pivot["fedprox"]
    fednova = pivot["fednova"]

    statistic, p_value = friedmanchisquare(
        fedavg,
        fedprox,
        fednova
    )

    n_blocks = len(pivot)

    k = 3

    kendalls_w = statistic / (
        n_blocks * (k - 1)
    )

    all_results.append(
        {
            "dataset": dataset_name,
            "blocks": n_blocks,
            "friedman_statistic": statistic,
            "p_value": p_value,
            "kendalls_w": kendalls_w
        }
    )

results = pd.DataFrame(
    all_results
)

print(results)