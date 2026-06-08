from pathlib import Path

import pandas as pd

# ============================================================
# LOAD DATA
# ============================================================

DATA_PATH = (
    Path("results")
    / "analysis_data"
    / "master_client_history.csv"
)

df = pd.read_csv(DATA_PATH)

# ============================================================
# FINAL ROUND ONLY
# ============================================================

max_round = df["round"].max()

df_final = df[
    df["round"] == max_round
].copy()

# ============================================================
# INTER-CLIENT VARIABILITY
# ============================================================

client_std = (
    df_final
    .groupby(
        [
            "paradigm",
            "dataset",
            "architecture",
            "aggregation",
            "seed"
        ]
    )["recall"]
    .std()
    .reset_index()
    .rename(
        columns={
            "recall": "client_recall_std"
        }
    )
)

# ============================================================
# SUMMARY BY PARADIGM
# ============================================================

summary = (
    client_std
    .groupby(
        ["dataset", "paradigm"]
    )
    .agg(
        mean_std=(
            "client_recall_std",
            "mean"
        ),
        std_std=(
            "client_recall_std",
            "std"
        )
    )
    .reset_index()
)

# ============================================================
# FORMAT
# ============================================================

summary["client_variability"] = (
    summary["mean_std"]
    .round(4)
    .astype(str)
    + " ± "
    + summary["std_std"]
    .round(4)
    .astype(str)
)

# ============================================================
# FINAL TABLE
# ============================================================

final_table = summary[
    [
        "dataset",
        "paradigm",
        "client_variability"
    ]
]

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

final_table.to_csv(
    output_dir /
    "client_variability_summary.csv",
    index=False
)

final_table.to_excel(
    output_dir /
    "client_variability_summary.xlsx",
    index=False
)

print("\nCLIENT VARIABILITY SUMMARY\n")

print(final_table)