from pathlib import Path

import pandas as pd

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
# RECALL SUMMARY
# ============================================================

summary = (
    df
    .groupby(
        ["dataset", "paradigm"]
    )["recall"]
    .agg(
        mean_recall="mean",
        std_recall="std",
        median_recall="median",
        min_recall="min",
        max_recall="max",
        count="count"
    )
    .reset_index()
)

# ============================================================
# FORMATTED COLUMN
# ============================================================

summary["recall_mean_std"] = (
    summary["mean_recall"]
    .round(4)
    .astype(str)
    + " ± "
    + summary["std_recall"]
    .round(4)
    .astype(str)
)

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

summary.to_csv(
    output_dir / "recall_summary.csv",
    index=False
)

summary.to_excel(
    output_dir / "recall_summary.xlsx",
    index=False
)

# ============================================================
# DISPLAY
# ============================================================

print("\nRecall Summary\n")

print(
    summary[
        [
            "dataset",
            "paradigm",
            "recall_mean_std"
        ]
    ]
)