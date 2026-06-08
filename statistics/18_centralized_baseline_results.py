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
# KEEP CENTRALIZED METRICS ONLY
# ============================================================

centralized = (
    df[
        [
            "dataset",
            "architecture",
            "seed",
            "centralized_roc_auc",
            "centralized_pr_auc",
            "centralized_recall",
            "centralized_f2_score",
            "centralized_balanced_accuracy"
        ]
    ]
    .drop_duplicates()
)

# ============================================================
# SUMMARY
# ============================================================

summary = (
    centralized
    .groupby(
        ["dataset", "architecture"]
    )
    .agg(
        roc_auc_mean=(
            "centralized_roc_auc",
            "mean"
        ),
        roc_auc_std=(
            "centralized_roc_auc",
            "std"
        ),

        pr_auc_mean=(
            "centralized_pr_auc",
            "mean"
        ),
        pr_auc_std=(
            "centralized_pr_auc",
            "std"
        ),

        recall_mean=(
            "centralized_recall",
            "mean"
        ),
        recall_std=(
            "centralized_recall",
            "std"
        ),

        f2_mean=(
            "centralized_f2_score",
            "mean"
        ),
        f2_std=(
            "centralized_f2_score",
            "std"
        ),

        ba_mean=(
            "centralized_balanced_accuracy",
            "mean"
        ),
        ba_std=(
            "centralized_balanced_accuracy",
            "std"
        )
    )
    .reset_index()
)

# ============================================================
# FORMAT
# ============================================================

summary["roc_auc"] = (
    summary["roc_auc_mean"].round(4).astype(str)
    + " ± "
    + summary["roc_auc_std"].round(4).astype(str)
)

summary["pr_auc"] = (
    summary["pr_auc_mean"].round(4).astype(str)
    + " ± "
    + summary["pr_auc_std"].round(4).astype(str)
)

summary["recall"] = (
    summary["recall_mean"].round(4).astype(str)
    + " ± "
    + summary["recall_std"].round(4).astype(str)
)

summary["f2_score"] = (
    summary["f2_mean"].round(4).astype(str)
    + " ± "
    + summary["f2_std"].round(4).astype(str)
)

summary["balanced_accuracy"] = (
    summary["ba_mean"].round(4).astype(str)
    + " ± "
    + summary["ba_std"].round(4).astype(str)
)

# ============================================================
# FINAL TABLE
# ============================================================

final_table = summary[
    [
        "dataset",
        "architecture",
        "roc_auc",
        "pr_auc",
        "recall",
        "f2_score",
        "balanced_accuracy"
    ]
]

print("\nCENTRALIZED BASELINE SUMMARY\n")
print(final_table)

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
    "centralized_baseline_summary.csv",
    index=False
)

final_table.to_excel(
    output_dir /
    "centralized_baseline_summary.xlsx",
    index=False
)