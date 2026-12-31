"""Draws the importance chart from the saved output: python3 results/plot_results.py"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))

with open(os.path.join(HERE, "feature_importance.txt")) as f:
    rows = [line.split() for line in f][:10][::-1]

fig, ax = plt.subplots(figsize=(7, 3.8))
bars = ax.barh([name for name, _ in rows], [float(score) for _, score in rows], height=0.55, color="#257de0")
ax.bar_label(bars, fmt="%.2f", padding=4, color="#191919", fontsize=9)
ax.set_title("Ten most important columns, random forest", loc="left", color="#191919", fontsize=12, pad=14)
ax.spines[:].set_visible(False)
ax.set_xticks([])
ax.tick_params(length=0, labelcolor="#191919")
fig.savefig(os.path.join(HERE, "feature_importance.png"), dpi=150, bbox_inches="tight", facecolor="white")
