from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# arrange files
folder = Path(__file__).resolve().parent
csv_file = folder / "shared_train.csv"
output_file = folder / "fig6_activity_vs_grade.png"

df = pd.read_csv(csv_file)

required_columns = {"total_events", "active_days", "course_numeric_grade"}


# css to plot
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "axes.edgecolor": "black",
    "axes.linewidth": 0.8,
    "axes.facecolor": "white",
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "xtick.color": "black",
    "ytick.color": "black",
    "text.color": "black",
    "grid.color": "0.75",
    "grid.linestyle": "--",
    "grid.linewidth": 0.7,
    "legend.frameon": True,
    "legend.framealpha": 0.95,
    "legend.edgecolor": "0.7",
})


# perform plots
fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.2), sharey=True)

charts = [
    ("total_events", "#1f77b4", "Total events", "Events in first 8 weeks"),
    ("active_days", "#08519c", "Active days", "Active days in first 8 weeks"),
]

for ax, (column, color, title, xlabel) in zip(axes, charts):

    x = df[column].to_numpy(dtype=float)
    y = df["course_numeric_grade"].to_numpy(dtype=float)

    # prepare
    valid = np.isfinite(x) & np.isfinite(y)
    x, y = x[valid], y[valid]

    # scatter 
    ax.scatter(x, y, s=16, alpha=0.45, color=color, edgecolor="none", zorder=3)

    # correlation
    if len(x) > 2:
        slope, intercept = np.polyfit(x, y, 1)
        line_x = np.linspace(x.min(), x.max(), 100)

        ax.plot(line_x, slope * line_x + intercept, color="black", lw=1.4, zorder=4)

        r = np.corrcoef(x, y)[0, 1]
        ax.text(
            0.04, 0.95, f"r = {r:.2f}   n = {len(x)}",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=10,
            fontweight="bold"
        )

    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.grid(True, axis="both", alpha=0.85)
    ax.tick_params(labelsize=10)


axes[0].set_ylabel("Final numeric grade")

fig.tight_layout(w_pad=2.0)
fig.savefig(output_file, dpi=250, bbox_inches="tight", pad_inches=0.05)

print(f"written: {output_file}")