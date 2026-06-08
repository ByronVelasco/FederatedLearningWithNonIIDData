from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# ============================================================
# LOAD TABLE
# ============================================================

data = [
    ["kidney", "cfl", 0.1133, 0.0284],
    ["kidney", "dfl", 0.0680, 0.0138],
    ["kidney", "hfl", 0.0998, 0.0212],
    ["kidney", "sdfl", 0.1308, 0.0468],
    ["smoking", "cfl", 0.1460, 0.0770],
    ["smoking", "dfl", 0.1218, 0.0284],
    ["smoking", "hfl", 0.1029, 0.0208],
    ["smoking", "sdfl", 0.1363, 0.0903],
]

df = pd.DataFrame(
    data,
    columns=[
        "dataset",
        "paradigm",
        "mean_variability",
        "std_variability"
    ]
)

# ============================================================
# SETTINGS
# ============================================================

paradigm_order = [
    "cfl",
    "sdfl",
    "dfl",
    "hfl"
]

dataset_order = [
    "kidney",
    "smoking"
]

# ============================================================
# FIGURE
# ============================================================

fig, axes = plt.subplots(
    1,
    2,
    figsize=(10, 4),
    sharey=True
)

for ax, dataset in zip(axes, dataset_order):

    subset = (
        df[df["dataset"] == dataset]
        .set_index("paradigm")
        .loc[paradigm_order]
        .reset_index()
    )

    x = np.arange(len(paradigm_order))

    ax.bar(
        x,
        subset["mean_variability"],
        yerr=subset["std_variability"],
        capsize=5
    )

    ax.set_xticks(x)
    ax.set_xticklabels(
        [p.upper() for p in paradigm_order]
    )

    ax.set_title(dataset.capitalize())

    ax.set_ylabel(
        "Client Recall Variability"
    )

    ax.grid(
        axis="y",
        linestyle="--",
        alpha=0.4
    )

# ============================================================
# LAYOUT
# ============================================================

fig.suptitle(
    "Inter-client Recall Variability at Final Communication Round",
    fontsize=12
)

plt.tight_layout()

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

plt.savefig(
    output_dir /
    "client_variability_barplot.pdf",
    dpi=300,
    bbox_inches="tight"
)

plt.show()