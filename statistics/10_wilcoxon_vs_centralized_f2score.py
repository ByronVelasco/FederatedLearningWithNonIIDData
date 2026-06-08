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
# PARADIGMS
# ============================================================

paradigms = [
    "cfl",
    "sdfl",
    "dfl",
    "hfl"
]

# ============================================================
# RESULTS
# ============================================================

all_results = []

for dataset_name in ["smoking", "kidney"]:

    dataset_df = df[
        df["dataset"] == dataset_name
    ]

    p_values = []

    temp_results = []

    for paradigm in paradigms:

        subset = dataset_df[
            dataset_df["paradigm"] == paradigm
        ]

        stat, p = wilcoxon(
            subset["f2_score"],
            subset["centralized_f2_score"],
            alternative="two-sided"
        )

        p_values.append(p)

        temp_results.append(
            {
                "dataset": dataset_name,
                "paradigm": paradigm,
                "wilcoxon_statistic": stat,
                "raw_p_value": p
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

    for i in range(len(temp_results)):

        temp_results[i]["holm_p_value"] = corrected_p[i]

        temp_results[i]["significant"] = reject[i]

    all_results.extend(temp_results)

# ============================================================
# SAVE
# ============================================================

results = pd.DataFrame(all_results)

output_dir = (
    Path("results")
    / "analysis"
)

output_dir.mkdir(exist_ok=True)

results.to_csv(
    output_dir
    / "wilcoxon_vs_centralized_f2score.csv",
    index=False
)

print(results)