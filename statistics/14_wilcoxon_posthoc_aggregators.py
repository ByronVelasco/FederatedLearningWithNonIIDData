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
# ONLY PARADIGMS WITH ALL AGGREGATORS
# ============================================================

df = df[
    df["paradigm"].isin(
        ["cfl", "sdfl", "hfl"]
    )
].copy()

# ============================================================
# SMOKING ONLY
# ============================================================

df = df[
    df["dataset"] == "smoking"
].copy()

# ============================================================
# CREATE BLOCKS
# ============================================================

pivot = (
    df
    .pivot_table(
        index=[
            "paradigm",
            "architecture",
            "seed"
        ],
        columns="aggregation",
        values="recall"
    )
    .dropna()
)

# ============================================================
# PAIRS
# ============================================================

pairs = [
    ("fedavg", "fedprox"),
    ("fedavg", "fednova"),
    ("fedprox", "fednova"),
]

# ============================================================
# WILCOXON
# ============================================================

results = []

raw_p_values = []

for a1, a2 in pairs:

    stat, p = wilcoxon(
        pivot[a1],
        pivot[a2],
        alternative="two-sided"
    )

    raw_p_values.append(p)

    results.append(
        {
            "comparison": f"{a1} vs {a2}",
            "wilcoxon_statistic": stat,
            "raw_p_value": p
        }
    )

# ============================================================
# HOLM CORRECTION
# ============================================================

reject, corrected_p, _, _ = multipletests(
    raw_p_values,
    alpha=0.05,
    method="holm"
)

for i in range(len(results)):

    results[i]["holm_p_value"] = corrected_p[i]

    results[i]["significant"] = reject[i]

results_df = pd.DataFrame(results)

print("\nSmoking Aggregation Post-hoc\n")
print(results_df)