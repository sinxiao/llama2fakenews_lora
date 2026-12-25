"""Generate two alternative 1280x640 social-preview cards for the repo.

    python docs/social_preview_variants.py

Outputs:
    docs/social_preview_light.png     — light theme, same messaging as the dark card
    docs/social_preview_academic.png  — paper-style card (serif, title of the report)

All numbers come from the per-epoch table in the defense deck, identical to
docs/training_curves.png, so headline figures stay consistent across assets.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch

W, H, DPI = 1280, 640, 160

ACC = {
    "LIAR": ([.5851, .6265, .6335, .6398, .6265, .6109,
              .6094, .6101, .5992, .6023, .6187, .6101]),
    "COVID-19": ([.8066, .8866, .92, .93, .94, .94,
                  .9466, .95, .9466, .95, .9533, .9533]),
    "FakeNews": ([.8433, .9366, .9566, .9566, .9533, .9666,
                  .9633, .9633, .9633, .9633, .9633, .9633]),
}


def new_fig(bg):
    fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI)
    fig.patch.set_facecolor(bg)
    return fig


def accent_bar(fig, colors):
    for i, c in enumerate(colors):
        fig.patches.append(Rectangle((0, 1 - (i + 1) / 3), 0.007, 1 / 3,
                                     transform=fig.transFigure,
                                     facecolor=c, edgecolor="none"))


def curves(fig, rect, palette, grid_color, label_color, lw=2.2, labels=True,
           offsets=None, fs=9.5, alpha=1.0, bg="#FFFFFF"):
    ax = fig.add_axes(rect)
    ax.set_facecolor(bg)
    offsets = offsets or {"LIAR": (6, 10), "COVID-19": (-4, -16), "FakeNews": (8, 8)}
    for name, vals in ACC.items():
        color = palette[name]
        xs = list(range(1, len(vals) + 1))
        ax.plot(xs, vals, color=color, lw=lw, solid_capstyle="round", alpha=alpha)
        if labels:
            best = max(range(len(vals)), key=lambda i: vals[i])
            ax.scatter([xs[best]], [vals[best]], s=42, facecolor="none",
                       edgecolor=color, lw=1.6, zorder=5)
            dx, dy = offsets[name]
            ax.annotate("%.2f%%" % (vals[best] * 100), xy=(xs[best], vals[best]),
                        xytext=(dx, dy), textcoords="offset points",
                        fontsize=fs, color=color, fontweight="bold",
                        va="center", ha="left" if dx >= 0 else "right")
    ax.set_xlim(0.3, 12.6)
    ax.set_ylim(0.54, 1.06)
    ax.set_xticks([])
    ax.set_yticks([0.6, 0.8, 1.0])
    ax.set_yticklabels([])
    ax.grid(True, axis="y", color=grid_color, lw=1.0)
    ax.set_axisbelow(True)
    for s in ("top", "right", "bottom", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=label_color, length=0)
    return ax


# ============================ light theme ============================
BG = "#F5F7FA"
FG = "#0E1726"
MUTED = "#5A6B7D"
GREEN, BLUE, RED = "#1F8A53", "#1B6FB8", "#C0392B"

fig = new_fig(BG)
accent_bar(fig, (GREEN, BLUE, RED))
curves(fig, [0.615, 0.175, 0.350, 0.545],
       {"LIAR": RED, "COVID-19": BLUE, "FakeNews": GREEN},
       "#D7DFE9", MUTED, bg=BG)
fig.text(0.615, 0.745, "validation accuracy / epoch", color=MUTED, fontsize=8.5, va="center")

fig.text(0.045, 0.855, "FAKE NEWS DETECTION  ·  LLAMA2-7B + LORA",
         color=GREEN, fontsize=10.5, fontweight="bold", va="center")
fig.text(0.042, 0.645, "96.66%", color=FG, fontsize=60, fontweight="bold", va="center")
fig.text(0.045, 0.495, "peak accuracy on FakeNews Challenge", color=FG, fontsize=13.5, va="center")
fig.text(0.045, 0.425, "binary real / fake  ·  12 epochs  ·  1× A100 40GB",
         color=MUTED, fontsize=10, va="center")

chips = [("LIAR", "63.98%", RED), ("COVID-19", "95.33%", BLUE), ("FakeNews", "96.66%", GREEN)]
x = 0.045
for label, value, color in chips:
    fig.patches.append(FancyBboxPatch((x, 0.245), 0.126, 0.092,
                                      boxstyle="round,pad=0.005,rounding_size=0.010",
                                      transform=fig.transFigure,
                                      facecolor="#FFFFFF", edgecolor=color, lw=1.3))
    fig.text(x + 0.063, 0.303, value, color=color, fontsize=13, fontweight="bold",
             ha="center", va="center")
    fig.text(x + 0.063, 0.269, label, color=MUTED, fontsize=8.5, ha="center", va="center")
    x += 0.140

fig.text(0.045, 0.135, "sinxiao / llama2fakenews_lora", color=FG, fontsize=11,
         fontweight="bold", va="center")
fig.text(0.045, 0.085, "PyTorch · PEFT/LoRA · transformers    |    MIT License",
         color=MUTED, fontsize=9, va="center")
fig.savefig("docs/social_preview_light.png", dpi=DPI, facecolor=BG)
plt.close(fig)
print("saved docs/social_preview_light.png")

# ============================ academic theme ============================
BG = "#FFFFFF"
INK = "#16202B"
MUTED = "#6B7785"
RULE = "#C9D2DC"
NAVY, TEAL, BROWN = "#21567B", "#2E7D6B", "#8C5A3B"

plt.rcParams["font.family"] = "DejaVu Serif"

fig = new_fig(BG)
accent_bar(fig, (NAVY, TEAL, BROWN))

# ---- left: title block ----
fig.text(0.045, 0.855, "An Improved Large Language Model for",
         color=INK, fontsize=19, fontweight="bold", va="center")
fig.text(0.045, 0.775, "Fake News Recognition System",
         color=INK, fontsize=19, fontweight="bold", va="center")

fig.add_artist(plt.Line2D([0.045, 0.575], [0.715, 0.715], color=RULE, lw=1.2,
                          transform=fig.transFigure))

fig.text(0.045, 0.650, "LoRA fine-tuning of LLaMA2-7B on three benchmark datasets",
         color=MUTED, fontsize=9.5, va="center")
fig.text(0.045, 0.575, "Peak accuracy within 12 epochs", color=INK, fontsize=11, va="center")
fig.text(0.045, 0.505, "LoRA adapts 0.10% of parameters, trainable on a single A100 40GB",
         color=MUTED, fontsize=9.5, va="center")

fig.text(0.045, 0.345, "Xu Huajie", color=INK, fontsize=11, fontweight="bold", va="center")
fig.text(0.045, 0.278, "School of Computing · UUM College of Arts and Sciences · 2023",
         color=MUTED, fontsize=9.5, va="center")

fig.add_artist(plt.Line2D([0.045, 0.575], [0.205, 0.205], color=RULE, lw=1.0,
                          transform=fig.transFigure))
fig.text(0.045, 0.135, "github.com/sinxiao/llama2fakenews_lora", color=NAVY,
         fontsize=10, va="center")
fig.text(0.045, 0.082, "Code and data released under the MIT License",
         color=MUTED, fontsize=8.5, va="center")

# ---- right: compact results table ----
ROWS = [("LIAR", "63.98%"), ("COVID-19 tweets", "95.33%"), ("FakeNews Challenge", "96.66%")]
COL_L, COL_R = 0.635, 0.955
fig.text(COL_L, 0.700, "Dataset", color=MUTED, fontsize=8.5, va="center")
fig.text(COL_R, 0.700, "Peak acc.", color=MUTED, fontsize=8.5, va="center", ha="right")
fig.add_artist(plt.Line2D([COL_L, COL_R], [0.672, 0.672], color=INK, lw=1.0,
                          transform=fig.transFigure))

y = 0.618
for name, value in ROWS:
    fig.text(COL_L, y, name, color=INK, fontsize=10.5, va="center")
    fig.text(COL_R, y, value, color=INK, fontsize=12, va="center", ha="right",
             fontweight="bold")
    y -= 0.085
    fig.add_artist(plt.Line2D([COL_L, COL_R], [y + 0.038, y + 0.038], color=RULE, lw=0.8,
                              transform=fig.transFigure))

fig.text(COL_L, 0.330, "LLaMA2-7B + LoRA · 12 epochs", color=MUTED, fontsize=8.5, va="center")
fig.text(COL_L, 0.278, "Baselines on the same data:", color=MUTED, fontsize=8, va="center")
fig.text(COL_L, 0.234, "SVM 93.46% (COVID-19)", color=MUTED, fontsize=8, va="center")
fig.text(COL_L, 0.190, "Decision Tree 99.55% (FakeNews)", color=MUTED, fontsize=8, va="center")

fig.savefig("docs/social_preview_academic.png", dpi=DPI, facecolor=BG)
plt.close(fig)
print("saved docs/social_preview_academic.png")
