from pathlib import Path
import pandas as pd

##############################################################
# LOAD DATA
##############################################################

DATA_PATH = Path("results") / "analysis_data" / "master_final_results.csv"

df = pd.read_csv(DATA_PATH)

##############################################################
# FILTER
##############################################################

df = df[
    (df["architecture"] == "deep_mlp")
    &
    (df["aggregation"] == "fedavg")
].copy()

##############################################################
# SUMMARY
##############################################################

summary = (
    df
    .groupby(
        ["dataset", "paradigm"]
    )
    .agg(
        roc_auc_mean=("roc_auc", "mean"),
        roc_auc_std=("roc_auc", "std"),

        pr_auc_mean=("pr_auc", "mean"),
        pr_auc_std=("pr_auc", "std"),

        recall_mean=("recall", "mean"),
        recall_std=("recall", "std"),

        f2_mean=("f2_score", "mean"),
        f2_std=("f2_score", "std"),

        ba_mean=("balanced_accuracy", "mean"),
        ba_std=("balanced_accuracy", "std")
    )
    .reset_index()
)

##############################################################
# FORMAT
##############################################################

for metric in [
    "roc_auc",
    "pr_auc",
    "recall",
    "f2",
    "ba"
]:

    if metric == "f2":

        summary["f2_score"] = (
            summary["f2_mean"].round(4).astype(str)
            + " ± "
            + summary["f2_std"].round(4).astype(str)
        )

    elif metric == "ba":

        summary["balanced_accuracy"] = (
            summary["ba_mean"].round(4).astype(str)
            + " ± "
            + summary["ba_std"].round(4).astype(str)
        )

    else:

        summary[metric] = (
            summary[f"{metric}_mean"].round(4).astype(str)
            + " ± "
            + summary[f"{metric}_std"].round(4).astype(str)
        )

##############################################################
# FINAL TABLE
##############################################################

final_table = summary[
    [
        "dataset",
        "paradigm",
        "roc_auc",
        "pr_auc",
        "recall",
        "f2_score",
        "balanced_accuracy"
    ]
]

print("\nDEEP_MLP + FEDAVG SUMMARY\n")
print(final_table)

##############################################################
# Optional save
##############################################################

output_dir = Path("results") / "analysis"
output_dir.mkdir(exist_ok = True)
final_table.to_csv(output_dir / "deep_mlp_fedavg_summary.csv", index = False)
final_table.to_excel(output_dir / "deep_mlp_fedavg_summary.xlsx", index = False)