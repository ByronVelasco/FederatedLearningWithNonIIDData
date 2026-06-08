from pathlib import Path

import pandas as pd

from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests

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
# BALANCED DESIGN
# ============================================================

df = df[
    df["aggregation"].isin(
        ["fedavg", "fedprox"]
    )
].copy()

# ============================================================
# PAIRS
# ============================================================

pairs = [
    ("cfl", "sdfl"),
    ("cfl", "dfl"),
    ("cfl", "hfl"),
    ("sdfl", "dfl"),
    ("sdfl", "hfl"),
    ("dfl", "hfl"),
]

# ============================================================
# RESULTS
# ============================================================

all_results = []

for dataset_name in ["smoking", "kidney"]:

    dataset_df = df[
        df["dataset"] == dataset_name
    ].copy()

    pivot = (
        dataset_df
        .pivot_table(
            index=[
                "architecture",
                "aggregation",
                "seed"
            ],
            columns="paradigm",
            values="f2_score"
        )
        .dropna()
    )

    p_values = []

    temporary_results = []

    for p1, p2 in pairs:

        stat, p = wilcoxon(
            pivot[p1],
            pivot[p2],
            alternative="two-sided"
        )

        p_values.append(p)

        temporary_results.append(
            {
                "dataset": dataset_name,
                "comparison": f"{p1} vs {p2}",
                "wilcoxon_statistic": stat,
                "raw_p_value": p,
            }
        )

    # ========================================================
    # HOLM CORRECTION
    # ========================================================

    reject, corrected_p, _, _ = multipletests(
        p_values,
        alpha=0.05,
        method="holm"
    )

    for i in range(len(temporary_results)):

        temporary_results[i]["holm_p_value"] = corrected_p[i]

        temporary_results[i]["significant"] = reject[i]

    all_results.extend(
        temporary_results
    )

# ============================================================
# SAVE
# ============================================================

results = pd.DataFrame(
    all_results
)

output_dir = (
    Path("results")
    / "analysis"
)

output_dir.mkdir(
    exist_ok=True
)

results.to_csv(
    output_dir
    / "wilcoxon_posthoc_f2score.csv",
    index=False
)

print("\nPost-hoc Wilcoxon Results\n")

print(results)