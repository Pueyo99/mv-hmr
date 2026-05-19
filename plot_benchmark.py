import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import seaborn as sns

sns.set_theme(style="whitegrid", font="serif")
plt.rcParams.update({
    "font.size": 13,
    "axes.titlesize": 14,
    "axes.labelsize": 13,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 12,
    "figure.dpi": 300,
})

lengths = [100, 200, 300, 500, 750, 1000]

mvv_ms         = np.array([0.005, 0.0055, 0.007, 0.009, 0.013, 0.017]) * 1000
transformer_ms = np.array([0.006, 0.008, 0.011, 0.025, 0.05, 0.088]) * 1000

BLUE   = "#4a7fbf"  # muted steel blue
ORANGE = "#d4763b"  # muted burnt orange

fig, ax = plt.subplots(figsize=(6, 3.5))

ax.plot(lengths, transformer_ms, marker="s", linewidth=2, markersize=6,
        color=ORANGE, label="Transformer", zorder=3)
ax.plot(lengths, mvv_ms,         marker="o", linewidth=2, markersize=6,
        color=BLUE,   label="MVV Block",   zorder=4)

ax.set_xlabel("Number of Frames")
ax.set_ylabel("Inference Time (ms)")
ax.set_xticks(lengths)
ax.xaxis.set_minor_locator(ticker.NullLocator())
ax.yaxis.grid(True, linestyle="--", linewidth=0.6, alpha=0.7)
ax.set_axisbelow(True)

legend = ax.legend(frameon=True, framealpha=0.95, edgecolor="#cccccc",
                   loc="upper left")

sns.despine(ax=ax, left=False, bottom=False)

plt.tight_layout(pad=0.5)
plt.savefig("benchmark_plot.pdf", bbox_inches="tight")
plt.savefig("benchmark_plot.png", bbox_inches="tight", dpi=300)
print("Saved to benchmark_plot.pdf / benchmark_plot.png")
