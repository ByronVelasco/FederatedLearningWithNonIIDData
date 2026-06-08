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
    )["f2_score"]
    .agg(
        mean_f2_score="mean",
        std_f2_score="std",
        median_f2_score="median",
        min_f2_score="min",
        max_f2_score="max",
        count="count"
    )
    .reset_index()
)

# ============================================================
# FORMATTED COLUMN
# ============================================================

summary["f2_score_mean_std"] = (
    summary["mean_f2_score"]
    .round(4)
    .astype(str)
    + " ± "
    + summary["std_f2_score"]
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
    output_dir / "f2score_summary.csv",
    index=False
)

summary.to_excel(
    output_dir / "f2score_summary.xlsx",
    index=False
)

# ============================================================
# DISPLAY
# ============================================================

print("\nf2-score Summary\n")

print(
    summary[
        [
            "dataset",
            "paradigm",
            "f2_score_mean_std"
        ]
    ]
)