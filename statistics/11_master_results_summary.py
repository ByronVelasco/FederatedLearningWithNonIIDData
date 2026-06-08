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
# SUMMARY STATISTICS
# ============================================================

summary = (
    df
    .groupby(
        ["dataset", "paradigm"]
    )
    .agg(
        mean_recall=("recall", "mean"),
        std_recall=("recall", "std"),

        mean_f2=("f2_score", "mean"),
        std_f2=("f2_score", "std"),

        mean_delta_recall=("delta_recall", "mean"),
        std_delta_recall=("delta_recall", "std"),

        mean_delta_f2=("delta_f2_score", "mean"),
        std_delta_f2=("delta_f2_score", "std")
    )
    .reset_index()
)

# ============================================================
# FORMAT COLUMNS
# ============================================================

summary["recall"] = (
    summary["mean_recall"].round(4).astype(str)
    + " ± "
    + summary["std_recall"].round(4).astype(str)
)

summary["f2_score"] = (
    summary["mean_f2"].round(4).astype(str)
    + " ± "
    + summary["std_f2"].round(4).astype(str)
)

summary["delta_recall"] = (
    summary["mean_delta_recall"].round(4).astype(str)
    + " ± "
    + summary["std_delta_recall"].round(4).astype(str)
)

summary["delta_f2_score"] = (
    summary["mean_delta_f2"].round(4).astype(str)
    + " ± "
    + summary["std_delta_f2"].round(4).astype(str)
)

# ============================================================
# ADD SIGNIFICANCE RESULTS
# ============================================================

significance_map = {
    ("smoking", "cfl"): "Significant",
    ("smoking", "sdfl"): "Significant",
    ("smoking", "dfl"): "Significant",
    ("smoking", "hfl"): "Significant",

    ("kidney", "cfl"): "Not Significant",
    ("kidney", "sdfl"): "Not Significant",
    ("kidney", "dfl"): "Significant",
    ("kidney", "hfl"): "Significant",
}

summary["vs_centralized"] = summary.apply(
    lambda row: significance_map[
        (row["dataset"], row["paradigm"])
    ],
    axis=1
)

# ============================================================
# FINAL TABLE
# ============================================================

final_table = summary[
    [
        "dataset",
        "paradigm",
        "recall",
        "f2_score",
        "delta_recall",
        "delta_f2_score",
        "vs_centralized"
    ]
]

# ============================================================
# SAVE
# ============================================================

output_dir = (
    Path("results")
    / "analysis"
)

output_dir.mkdir(exist_ok=True)

final_table.to_csv(
    output_dir / "master_results_summary.csv",
    index=False
)

final_table.to_excel(
    output_dir / "master_results_summary.xlsx",
    index=False
)

# ============================================================
# OPTIONAL LATEX TABLE
# ============================================================

with open(
    output_dir / "master_results_summary.tex",
    "w"
) as f:

    f.write(
        final_table.to_latex(
            index=False,
            escape=False
        )
    )

# ============================================================
# DISPLAY
# ============================================================

print("\nMASTER RESULTS SUMMARY\n")

print(final_table)