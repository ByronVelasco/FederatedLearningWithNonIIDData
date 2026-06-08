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
# KEEP ONLY PARADIGMS WITH ALL AGGREGATORS
# ============================================================

df = df[
    df["paradigm"].isin(
        ["cfl", "sdfl", "hfl"]
    )
].copy()

# ============================================================
# AGGREGATION SUMMARY
# ============================================================

summary = (
    df
    .groupby(
        ["dataset", "aggregation"]
    )
    .agg(
        mean_recall=("recall", "mean"),
        std_recall=("recall", "std"),

        mean_f2=("f2_score", "mean"),
        std_f2=("f2_score", "std"),

        count=("recall", "count")
    )
    .reset_index()
)

# ============================================================
# FORMAT RESULTS
# ============================================================

summary["recall"] = (
    summary["mean_recall"]
    .round(4)
    .astype(str)
    + " ± "
    + summary["std_recall"]
    .round(4)
    .astype(str)
)

summary["f2_score"] = (
    summary["mean_f2"]
    .round(4)
    .astype(str)
    + " ± "
    + summary["std_f2"]
    .round(4)
    .astype(str)
)

# ============================================================
# FINAL TABLE
# ============================================================

final_table = summary[
    [
        "dataset",
        "aggregation",
        "recall",
        "f2_score",
        "count"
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
    output_dir / "aggregation_summary.csv",
    index=False
)

final_table.to_excel(
    output_dir / "aggregation_summary.xlsx",
    index=False
)

with open(
    output_dir / "aggregation_summary.tex",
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

print("\nAggregation Summary\n")

print(final_table)