"""Plot selected-case character lengths from the qualitative export."""
import csv
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/cpmem-matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs/qualitative_figure_data_2026-10-10"
with (DATA / "compression_summary.csv").open(newline="") as handle:
    rows = list(csv.DictReader(handle))

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                     "pdf.fonttype": 42, "svg.fonttype": "none"})
fig, axes = plt.subplots(1, 3, figsize=(15, 6.5))
fig.subplots_adjust(left=.055, right=.975, top=.76, bottom=.24, wspace=.28)
colors = ["#7DAEE0", "#66C2A5", "#E78AC3"]
fields = ["raw_history_characters", "compact_state_characters", "injected_context_characters"]
labels = {
    "MemBench": ["Aggregation: events/10", "Update: events/0", "Comparison failure: events/5"],
    "LoCoMo": ["Temporal: conv-26:10", "Case: conv-49:65", "Retrieval failure: conv-26:103"],
    "AlpsBench": ["High soft-score: ...74923", "Empty extraction: ...111870", "Update case: ...6274"],
}
for ax, dataset in zip(axes, labels):
    group = [row for row in rows if row["dataset"] == dataset]
    maximum = max(float(row[field]) for row in group for field in fields) / 1000
    for i, (row, label) in enumerate(zip(group, labels[dataset])):
        base = i * 1.6
        ax.text(0, base - .34, label, fontsize=10, weight="medium")
        for j, field in enumerate(fields):
            value = int(row[field])
            y = base + j * .25
            ax.barh(y, value / 1000, height=.19, color=colors[j], zorder=3)
            ax.text(value / 1000 + maximum * .015, y, f"{value:,}", va="center", fontsize=9)
        ratio = float(row["injection_character_reduction"])
        if int(row["fact_count"]) == 0:
            note = "Empty output; extraction failure"
            color = "#EA8379"
        elif ratio < 0:
            note = f"Final context: {1 - ratio:.2f}x history length"
            color = "#EA8379"
        else:
            note = f"Final text: {ratio:.1%} shorter than history"
            color = "#4B5563"
        ax.text(0, base + .9, note, fontsize=8.8, color=color)
    ax.set_title(dataset, loc="left", fontsize=14, weight="bold", pad=17)
    ax.plot([0, 1], [1.04, 1.04], transform=ax.transAxes,
            color="#B395BD", linewidth=2, clip_on=False)
    ax.set_ylim(4.5, -.55)
    ax.set_xlim(0, maximum * 1.24)
    ax.set_yticks([])
    ax.set_xlabel("Text length (thousand characters)", labelpad=9)
    ax.grid(axis="x", color="#E4E7EB", linewidth=.7, zorder=0)
    ax.tick_params(axis="x", length=0, colors="#505965")
    for side in ["left", "right", "top"]:
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#CDD2D8")

fig.suptitle("From conversation history to compact memory context", fontsize=19, x=.055, ha="left", y=.965)
fig.text(.055, .91, "Nine selected cases from completed experiments; lengths are descriptive, not dataset averages.", color="#505965", fontsize=11)
fig.legend(handles=[Patch(facecolor=color, label=label) for color, label in zip(colors, [
    "Raw dialogue", "Compact current-state view", "Final context / selected-memory text*"
])], loc="upper left", bbox_to_anchor=(.05, .88), ncol=3, frameon=False)
fig.text(.055, .135,
         "* MemBench / LoCoMo: logged injected context. AlpsBench: reconstructed Task-1 selected-memory text, not logged prompt injection.\n"
         "Compact state view omits evidence and version history; it is not total storage size. Panel x-axis scales differ.\n"
         "Character counts follow the exporter (JavaScript UTF-16 code units), not model tokens. Compression alone does not measure retained meaning.",
         fontsize=9, color="#505965", va="top", linespacing=1.6)
for suffix in ["png", "pdf", "svg"]:
    target = DATA / f"compression_cases.{suffix}"
    fig.savefig(target, dpi=220, facecolor="white")
    print(target)
plt.close(fig)
