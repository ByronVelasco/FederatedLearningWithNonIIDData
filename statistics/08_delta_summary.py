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
# DELTA RECALL
# ============================================================

recall_summary = (
    df
    .groupby(
        ["dataset", "paradigm"]
    )["delta_recall"]
    .agg(
        mean_delta="mean",
        std_delta="std"
    )
    .reset_index()
)

recall_summary["delta_recall_mean_std"] = (
    recall_summary["mean_delta"]
    .round(4)
    .astype(str)
    + " ± "
    + recall_summary["std_delta"]
    .round(4)
    .astype(str)
)

# ============================================================
# DELTA F2
# ============================================================

f2_summary = (
    df
    .groupby(
        ["dataset", "paradigm"]
    )["delta_f2_score"]
    .agg(
        mean_delta="mean",
        std_delta="std"
    )
    .reset_index()
)

f2_summary["delta_f2_mean_std"] = (
    f2_summary["mean_delta"]
    .round(4)
    .astype(str)
    + " ± "
    + f2_summary["std_delta"]
    .round(4)
    .astype(str)
)

# ============================================================
# DISPLAY
# ============================================================

print("\nDELTA RECALL\n")
print(
    recall_summary[
        [
            "dataset",
            "paradigm",
            "delta_recall_mean_std"
        ]
    ]
)

print("\nDELTA F2-SCORE\n")
print(
    f2_summary[
        [
            "dataset",
            "paradigm",
            "delta_f2_mean_std"
        ]
    ]
)