"""Draw figures/ANN_architecture.png (16:9, 300 dpi) from the real run summaries of notebooks 01 and 02."""
import json, os
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle

ks = json.load(open("results/kse/summary.json"))
ts = json.load(open("results/telco/summary.json"))
kb, tb = ks["best_ann"], ts["best_ann"]
BLUE, ORANGE, GREY, DARK = "#2a6fb0", "#d9822b", "#9aa5b1", "#1f2933"

fig = plt.figure(figsize=(16, 9))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 16); ax.set_ylim(0, 9); ax.axis("off"); ax.set_aspect("equal")
ax.text(8, 8.68, "ANN pipelines and tuned networks — KSE-100 regression vs Telco churn classification",
        ha="center", va="center", fontsize=17, weight="bold", color=DARK)

# ---------------- top: two pipeline rows ----------------
order = "ARIMA(%d,%d,%d)" % tuple(ks["arima_order"])
kse_steps = [("1 Load", "Date + Close\nonly"), ("2 Clean", "day-first dates\ndrop Sunday row\nkeep 2008 floor"),
             ("3 Features", "raw Close_t\n+ 4 lags\n→ next Close"), ("4 Split", "chronological\n90% DEV\n10% TEST"),
             ("5 CV", "expanding window\n10 folds\n80/20 inside"), ("6 Scale", "StandardScaler\nfeatures\n+ target"),
             ("7 Baseline", f"{order}\nAIC on DEV\none-step rolling"), ("8 Base ANN", "32-16 ReLU\nMSE, Adam\nearly stop"),
             ("9 Tune", f"8 configs × 10 folds\nbest {kb['units1']:.0f}-{kb['units2']:.0f}\ndrop {kb['dropout']:g}, lr {kb['lr']:g}"),
             ("10 Evaluate", "RMSE, MAE, MAPE\nR², Dir. accuracy\n+ Diebold-Mariano")]
tel_steps = [("1 Load", "21 standard cols\n(leakage cols\nexcluded)"), ("2 Clean", "drop ID\nTotalCharges\nblanks → 0"),
             ("3 EDA", "26.5% churn\n(imbalanced)"), ("4 Split", "stratified\n80/20\nrandom_state 42"),
             ("5 Preprocess", "ColumnTransformer\none-hot +\nStandardScaler"),
             ("6 Baseline", f"Logistic Reg.\nbalanced\nCV AUC {ts['lr_cv_auc'][0]:.3f}"),
             ("7 Base ANN", "32-16 ReLU\nsigmoid, BCE\nclass weights"),
             ("8 Tune", f"StratifiedKFold 10\nbest {tb['units1']:.0f}-{tb['units2']:.0f}\ndrop {tb['dropout']:g}, lr {tb['lr']:g}"),
             ("9 Final test", f"test once\nat 0.5 and at\nCV threshold {ts['best_f1_threshold']:.2f}"),
             ("10 Metrics", "Accuracy, Precision\nRecall, F1\nROC-AUC")]


def pipeline(y, steps, color, label):
    ax.text(0.15, y + 0.95, label, fontsize=12.5, weight="bold", color=color, va="center")
    w, gap, x0 = 1.43, 0.12, 0.2
    for i, (title, body) in enumerate(steps):
        x = x0 + i * (w + gap)
        ax.add_patch(FancyBboxPatch((x, y - 0.62), w, 1.27, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    fc="white", ec=color, lw=1.6))
        ax.add_patch(FancyBboxPatch((x, y + 0.33), w, 0.32, boxstyle="round,pad=0.02,rounding_size=0.08", fc=color, ec=color))
        ax.text(x + w / 2, y + 0.49, title, ha="center", va="center", fontsize=8.8, weight="bold", color="white")
        ax.text(x + w / 2, y - 0.14, body, ha="center", va="center", fontsize=7.4, color=DARK, linespacing=1.25)
        if i < len(steps) - 1:
            ax.annotate("", xy=(x + w + gap, y), xytext=(x + w, y), arrowprops=dict(arrowstyle="-|>", color=color, lw=1.2))


pipeline(7.3, kse_steps, BLUE, "KSE-100 — Regression (predict next-day Close)")
pipeline(5.15, tel_steps, ORANGE, "Telco — Classification (predict churn)")


# ---------------- bottom: neuron diagrams ----------------
def network(x0, layers_, color, title, footer):
    """layers_: list of (label lines, total neurons)."""
    xs = [x0 + i * 1.55 for i in range(len(layers_))]
    yc, step = 2.25, 0.36
    pos = []
    for x, (_, total) in zip(xs, layers_):
        shown = list(range(total)) if total <= 5 else [0, 1, None, total - 2, total - 1]
        ys, pts = [yc + (len(shown) - 1) / 2 * step - k * step for k in range(len(shown))], []
        for yy, s in zip(ys, shown):
            if s is None:
                ax.text(x, yy, "⋮", ha="center", va="center", fontsize=13, color=DARK)
            else:
                pts.append((x, yy))
        pos.append(pts)
    for a, b in zip(pos[:-1], pos[1:]):                                         # connections
        for p in a:
            for q in b:
                ax.plot([p[0], q[0]], [p[1], q[1]], color=GREY, lw=0.45, alpha=0.7, zorder=1)
    for pts, (x, (lab, _)) in zip(pos, zip(xs, layers_)):
        for p in pts:
            ax.add_patch(Circle(p, 0.12, fc="white", ec=color, lw=1.5, zorder=2))
        ax.text(x, 1.15, lab, ha="center", va="top", fontsize=7.8, color=DARK, linespacing=1.25)
    ax.text((xs[0] + xs[-1]) / 2, 3.55, title, ha="center", fontsize=11, weight="bold", color=color)
    ax.text((xs[0] + xs[-1]) / 2, 0.18, footer, ha="center", fontsize=8.3, color=DARK)


def params(n_in, u1):
    u2 = u1 // 2
    return n_in * u1 + u1, u1 * u2 + u2, u2 + 1


for (x0, b, n_in, color, name, out_act, loss, in_lab) in [
        (0.75, kb, 5, BLUE, "KSE-100 ANN (tuned)", "linear", "MSE", "Close_t +\n4 lags"),
        (7.0, tb, ts["n_inputs"], ORANGE, "Telco ANN (tuned)", "sigmoid", "binary cross-entropy", "encoded\nfeatures")]:
    u1, u2 = int(b["units1"]), int(b["units2"])
    p1, p2, p3 = params(n_in, u1)
    network(x0, [(f"Input\n{n_in} {in_lab}", n_in),
                 (f"Hidden 1\n{u1} ReLU\n{n_in}×{u1}+{u1} = {p1:,}\ndropout {b['dropout']:g}", u1),
                 (f"Hidden 2\n{u2} ReLU\n{u1}×{u2}+{u2} = {p2:,}", u2),
                 (f"Output\n1 {out_act}\n{u2}×1+1 = {p3}", 1)],
            color, name, f"Loss: {loss}  ·  Adam, lr = {b['lr']:g}  ·  batch 32  ·  total {p1 + p2 + p3:,} parameters (weights + biases)")

# ---------------- inset: one neuron ----------------
ix, iy = 13.25, 0.35
ax.add_patch(FancyBboxPatch((ix, iy), 2.55, 3.35, boxstyle="round,pad=0.03,rounding_size=0.1", fc="#f5f7fa", ec=GREY, lw=1))
ax.text(ix + 1.27, iy + 3.08, "One neuron", ha="center", fontsize=10.5, weight="bold", color=DARK)
nx, ny = ix + 1.65, iy + 1.95
for k, lab in enumerate(["x₁", "x₂", "x₃"]):
    yy = ny + 0.5 - k * 0.5
    ax.text(ix + 0.3, yy, lab, ha="center", va="center", fontsize=9.5)
    ax.annotate("", xy=(nx - 0.3, ny), xytext=(ix + 0.45, yy), arrowprops=dict(arrowstyle="-|>", color=GREY, lw=1))
    ax.text(ix + 0.85, (yy + ny) / 2 + 0.1, f"w{'₁₂₃'[k]}", fontsize=7.5, color=GREY)
ax.add_patch(Circle((nx, ny), 0.3, fc="white", ec=BLUE, lw=1.6))
ax.text(nx, ny, "Σ | f", ha="center", va="center", fontsize=8.5, weight="bold")
ax.annotate("", xy=(ix + 2.45, ny), xytext=(nx + 0.3, ny), arrowprops=dict(arrowstyle="-|>", color=DARK, lw=1))
ax.text(ix + 2.4, ny + 0.17, "a", fontsize=9.5, ha="center")
ax.text(ix + 1.27, iy + 0.85, "z = w·x + b\na = ReLU(z) = max(0, z)", ha="center", va="center", fontsize=9.3,
        family="monospace", linespacing=1.6)
ax.text(ix + 1.27, iy + 0.25, "output layer: linear (KSE) / sigmoid (Telco)", ha="center", fontsize=6.6, color=GREY)

os.makedirs("figures", exist_ok=True)
fig.savefig("figures/ANN_architecture.png", dpi=300)
print("saved figures/ANN_architecture.png")
