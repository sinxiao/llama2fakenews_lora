"""Generate the GitHub social preview card (1280x640).

Run:  python docs/social_preview.py
Output: docs/social_preview.png
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch

W, H, DPI = 1280, 640, 160

BG = "#0E1726"
FG = "#FFFFFF"
MUTED = "#A9B6C9"
GRID = "#22303F"
GREEN = "#3FBF7F"
BLUE = "#4A9EE8"
RED = "#E1624F"

# per-epoch validation accuracy (source: defense-deck per-epoch table)
ACC = {
    "LIAR": ([.5851, .6265, .6335, .6398, .6265, .6109,
              .6094, .6101, .5992, .6023, .6187, .6101], RED, (6, 10)),
    "COVID-19": ([.8066, .8866, .92, .93, .94, .94,
                  .9466, .95, .9466, .95, .9533, .9533], BLUE, (-4, -16)),
    "FakeNews": ([.8433, .9366, .9566, .9566, .9533, .9666,
                  .9633, .9633, .9633, .9633, .9633, .9633], GREEN, (8, 8)),
}

fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI)
fig.patch.set_facecolor(BG)

# tri-colour accent bar on the left edge
for i, color in enumerate((GREEN, BLUE, RED)):
    fig.patches.append(Rectangle((0, 1 - (i + 1) / 3), 0.007, 1 / 3,
                                 transform=fig.transFigure,
                                 facecolor=color, edgecolor="none"))

# ---------- right: accuracy trajectories, each labelled at its peak ----------
ax = fig.add_axes([0.615, 0.175, 0.350, 0.545])
ax.set_facecolor(BG)
for name, (vals, color, offset) in ACC.items():
    xs = list(range(1, len(vals) + 1))
    ax.plot(xs, vals, color=color, lw=2.2, solid_capstyle="round", alpha=0.95)
    best = max(range(len(vals)), key=lambda i: vals[i])
    ax.scatter([xs[best]], [vals[best]], s=46, facecolor=BG,
               edgecolor=color, lw=1.8, zorder=5)
    ax.annotate("%.2f%%" % (vals[best] * 100), xy=(xs[best], vals[best]),
                xytext=offset, textcoords="offset points",
                fontsize=9.5, color=color, fontweight="bold", va="center",
                ha="left" if offset[0] >= 0 else "right")
ax.set_xlim(0.3, 12.6)
ax.set_ylim(0.54, 1.06)
ax.set_xticks([])
ax.set_yticks([0.6, 0.7, 0.8, 0.9, 1.0])
ax.grid(True, axis="y", color=GRID, lw=1.0)
ax.set_axisbelow(True)
for side in ("top", "right", "bottom", "left"):
    ax.spines[side].set_visible(False)
ax.tick_params(colors=MUTED, labelsize=8, length=0, pad=4)
ax.set_yticklabels([])  # 数值由左侧主视觉与色块承担，避免与副标题挤压
fig.text(0.615, 0.745, "validation accuracy / epoch", color=MUTED, fontsize=8.5, va="center")

# ---------- left: text block ----------
fig.text(0.045, 0.855, "FAKE NEWS DETECTION  ·  LLAMA2-7B + LORA",
         color=GREEN, fontsize=10.5, fontweight="bold", va="center")

fig.text(0.042, 0.645, "96.66%", color=FG, fontsize=60, fontweight="bold", va="center")
fig.text(0.045, 0.495, "peak accuracy on FakeNews Challenge",
         color=FG, fontsize=13.5, va="center")
fig.text(0.045, 0.425, "binary real / fake  ·  12 epochs  ·  1× A100 40GB",
         color=MUTED, fontsize=10, va="center")

chips = [("LIAR", "63.98%", RED), ("COVID-19", "95.33%", BLUE), ("FakeNews", "96.66%", GREEN)]
x = 0.045
for label, value, color in chips:
    fig.patches.append(FancyBboxPatch((x, 0.245), 0.126, 0.092,
                                      boxstyle="round,pad=0.005,rounding_size=0.010",
                                      transform=fig.transFigure,
                                      facecolor="#16233A", edgecolor=color, lw=1.2))
    fig.text(x + 0.063, 0.303, value, color=color, fontsize=13,
             fontweight="bold", ha="center", va="center")
    fig.text(x + 0.063, 0.269, label, color=MUTED, fontsize=8.5,
             ha="center", va="center")
    x += 0.140

fig.text(0.045, 0.135, "sinxiao / llama2fakenews_lora", color=FG, fontsize=11,
         fontweight="bold", va="center")
fig.text(0.045, 0.085, "PyTorch · PEFT/LoRA · transformers    |    MIT License",
         color=MUTED, fontsize=9, va="center")

fig.savefig("docs/social_preview.png", dpi=DPI, facecolor=BG)
print("saved docs/social_preview.png (%dx%d)" % (W, H))
