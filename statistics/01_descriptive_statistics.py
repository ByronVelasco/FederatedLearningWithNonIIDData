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
# METRICS
# ============================================================

metrics = [
    "roc_auc",
    "pr_auc",
    "recall",
    "f2_score",
    "balanced_accuracy"
]

# ============================================================
# DESCRIPTIVE STATISTICS
# ============================================================

group_cols = [
    "paradigm",
    "dataset",
    "architecture",
    "aggregation"
]

descriptive = (
    df
    .groupby(group_cols)[metrics]
    .agg([
        "mean",
        "std",
        "median",
        "min",
        "max"
    ])
)

descriptive = descriptive.reset_index()

# ============================================================
# FLATTEN COLUMN NAMES
# ============================================================

descriptive.columns = [
    "_".join(col).strip("_")
    if isinstance(col, tuple)
    else col
    for col in descriptive.columns
]

# ============================================================
# OUTPUT
# ============================================================

output_dir = (
    Path("results")
    / "analysis"
)

output_dir.mkdir(
    exist_ok=True
)

csv_path = (
    output_dir
    / "descriptive_statistics.csv"
)

xlsx_path = (
    output_dir
    / "descriptive_statistics.xlsx"
)

tex_path = (
    output_dir
    / "descriptive_statistics.tex"
)

descriptive.to_csv(
    csv_path,
    index=False
)

descriptive.to_excel(
    xlsx_path,
    index=False
)

with open(tex_path, "w") as f:
    f.write(
        descriptive.to_latex(
            index=False,
            float_format="%.4f"
        )
    )

# ============================================================
# SUMMARY
# ============================================================

print("\nDescriptive statistics generated.\n")

print(
    f"Rows: {descriptive.shape[0]}"
)

print(
    f"Columns: {descriptive.shape[1]}"
)

print(
    f"\nCSV: {csv_path}"
)

print(
    f"XLSX: {xlsx_path}"
)

print(
    f"TEX: {tex_path}"
)