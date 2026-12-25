"""Generate README figures: training curves + cross-model comparison."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

EPOCHS = list(range(1, 13))

DATA = {
    "LIAR": {
        "acc": [0.5851, 0.6265, 0.6335, 0.6398, 0.6265, 0.6109,
                0.6094, 0.6101, 0.5992, 0.6023, 0.6187, 0.6101],
        "loss": [0.7348, 0.6470, 0.6419, 0.6516, 0.6959, 0.7749,
                 0.8714, 0.9893, 1.1451, 1.2756, 1.4136, 1.4672],
    },
    "COVID-19 tweets": {
        "acc": [0.8066, 0.8866, 0.9200, 0.9300, 0.9400, 0.9400,
                0.9466, 0.9500, 0.9466, 0.9500, 0.9533, 0.9533],
        "loss": [0.4844, 0.2870, 0.2025, 0.1834, 0.1833, 0.2047,
                 0.1967, 0.2100, 0.2134, 0.2217, 0.2261, 0.2417],
    },
    "FakeNews Challenge": {
        "acc": [0.8433, 0.9366, 0.9566, 0.9566, 0.9533, 0.9666,
                0.9633, 0.9633, 0.9633, 0.9633, 0.9633, 0.9633],
        "loss": [0.3528, 0.1736, 0.1660, 0.1716, 0.1771, 0.1614,
                 0.1616, 0.1693, 0.1778, 0.1896, 0.1911, 0.2010],
    },
}

COLORS = {"LIAR": "#c0392b", "COVID-19 tweets": "#1f77b4", "FakeNews Challenge": "#2c8a4b"}
PEAK_OFFSET = {"LIAR": (8, -22), "COVID-19 tweets": (10, -22), "FakeNews Challenge": (10, 12)}
LOSS_OFFSET = {"LIAR": (8, 12), "COVID-19 tweets": (10, 14), "FakeNews Challenge": (10, 14)}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#cccccc",
    "axes.labelcolor": "#333333",
    "xtick.color": "#555555",
    "ytick.color": "#555555",
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
})

# ---------- Figure 1: training curves ----------
fig, axes = plt.subplots(3, 2, figsize=(10.5, 9.4), dpi=160)
fig.suptitle("LLaMA2-7B + LoRA fine-tuning: 12 epochs on three datasets",
             fontsize=13, fontweight="bold", y=0.985)

for row, (name, d) in enumerate(DATA.items()):
    color = COLORS[name]
    acc_ax, loss_ax = axes[row][0], axes[row][1]

    acc_ax.plot(EPOCHS, d["acc"], marker="o", ms=4, lw=1.8, color=color)
    best = max(range(len(d["acc"])), key=lambda i: d["acc"][i])
    acc_ax.scatter([EPOCHS[best]], [d["acc"][best]], s=80, facecolor="none",
                   edgecolor="#d35400", lw=1.6, zorder=5)
    acc_ax.annotate("peak %.2f%% @ epoch %d" % (d["acc"][best] * 100, EPOCHS[best]),
                    xy=(EPOCHS[best], d["acc"][best]), xytext=PEAK_OFFSET[name],
                    textcoords="offset points", fontsize=8.5, color="#d35400",
                    fontweight="bold")
    acc_ax.set_title("%s — validation accuracy" % name)
    acc_ax.set_ylim(0.55 if name == "LIAR" else 0.80, 1.0)
    acc_ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))

    loss_ax.plot(EPOCHS, d["loss"], marker="s", ms=3.5, lw=1.8, color=color, ls="--")
    mn = min(range(len(d["loss"])), key=lambda i: d["loss"][i])
    loss_ax.annotate("min %.3f @ epoch %d" % (d["loss"][mn], EPOCHS[mn]),
                     xy=(EPOCHS[mn], d["loss"][mn]), xytext=LOSS_OFFSET[name],
                     textcoords="offset points", fontsize=8.5, color="#555555",
                    ha="left")
    loss_ax.set_title("%s — validation loss" % name)
    lo, hi = min(d["loss"]), max(d["loss"])
    pad = (hi - lo) * 0.12
    loss_ax.set_ylim(lo - pad * 0.8, hi + pad * 2.2)

    for ax in (acc_ax, loss_ax):
        ax.set_xlabel("Epoch")
        ax.set_xticks(EPOCHS)
        ax.grid(True, alpha=0.25, lw=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

for r in range(3):
    axes[r][0].set_ylabel("Accuracy")
    axes[r][1].set_ylabel("Loss")

fig.text(0.5, 0.004,
         "Validation loss rises after the peak on all three datasets — small-sample overfitting; "
         "5-6 epochs would be enough.",
         ha="center", fontsize=8.5, color="#777777")
fig.tight_layout(rect=[0, 0.022, 1, 0.96])
fig.savefig("docs/training_curves.png", bbox_inches="tight", facecolor="white")
print("saved docs/training_curves.png")

# ---------- Figure 2: comparison with prior methods ----------
PANELS = [
    ("LIAR", [("LLaMA2 + LoRA (ours)", 63.98, "#c0392b"), ("KnowBert-W+W [45]", 28.95, "#9e9e9e")]),
    ("COVID-19 tweets", [("LLaMA2 + LoRA (ours)", 95.33, "#1f77b4"), ("SVM [60]", 93.46, "#9e9e9e")]),
    ("FakeNews Challenge",
     [("LLaMA2 + LoRA (ours)", 96.66, "#2c8a4b"), ("Naive Bayes [61]", 93.73, "#9e9e9e"),
      ("Decision Tree [61]", 99.55, "#9e9e9e")]),
]

fig2, axs = plt.subplots(1, 3, figsize=(11.5, 4.2), dpi=160, gridspec_kw={"width_ratios": [2, 2, 3]})
fig2.suptitle("Peak accuracy within 12 epochs vs. prior methods",
              fontsize=13, fontweight="bold", y=1.0)

for ax, (title, items) in zip(axs, PANELS):
    labels = [i[0] for i in items]
    vals = [i[1] for i in items]
    cols = [i[2] for i in items]
    y = np.arange(len(items))[::-1]
    bars = ax.barh(y, vals, color=cols, height=0.42)
    ax.set_ylim(-0.65, len(items) - 0.35)
    for yy, v in zip(y, vals):
        ax.text(v + 1.0, yy, "%.2f%%" % v, va="center", fontsize=9,
                fontweight="bold", color="#333333")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlim(0, 112)
    ax.set_title(title, fontweight="bold")
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(decimals=0))
    ax.grid(True, axis="x", alpha=0.25, lw=0.6)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)

fig2.text(0.5, -0.04,
          "Only baselines reported on the same dataset in the literature are shown. "
          "LLaMA2 wins on LIAR and COVID-19, but Decision Tree still beats it on FakeNews Challenge.",
          ha="center", fontsize=8.5, color="#777777")
fig2.tight_layout()
fig2.savefig("docs/results_comparison.png", bbox_inches="tight", facecolor="white")
print("saved docs/results_comparison.png")
