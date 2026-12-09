"""Build slides/: slide-sized PNGs (16:9, large fonts) from the outputs of notebooks 01 and 02, plus copies of the
RESULTS files and the architecture figure, and ASSETS.md describing each file.
Run AFTER both notebooks and make_architecture_figure.py:  python src/make_slides_assets.py (from the repo root)"""
import json, os, shutil
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, roc_curve, roc_auc_score

K, T, A = "results/kse", "results/telco", "slides"
os.makedirs(A, exist_ok=True)
plt.rcParams.update({"font.size": 16, "axes.titlesize": 20, "axes.labelsize": 17, "legend.fontsize": 14,
                     "xtick.labelsize": 14, "ytick.labelsize": 14, "axes.spines.top": False, "axes.spines.right": False})
BLUE, ORANGE, GREEN, RED, GREY = "#2a6fb0", "#d9822b", "#3a9d5d", "#c0392b", "#7b8794"
ks, ts = json.load(open(f"{K}/summary.json")), json.load(open(f"{T}/summary.json"))
assets = []                                                        # (file name, one-line description)


def save(name, desc):
    plt.tight_layout()
    plt.savefig(f"{A}/{name}", dpi=150)                            # 13.33 x 7.5 in -> 2000 x 1125 px
    plt.close()
    assets.append((name, desc))


def fig():
    return plt.subplots(figsize=(13.33, 7.5))


def copy(src, name, desc):
    shutil.copy(src, f"{A}/{name}")
    assets.append((name, desc))


# ------------------------------- copies -------------------------------
# results/RESULTS_*.md are not copied here (they live in results/)
# copy("RESULTS_KSE.md", "RESULTS_KSE.md", "All KSE-100 numbers from notebook 01 (data, stationarity, ARIMA, CV grid, test table, random-walk reference, Diebold-Mariano, importance).")
# copy("RESULTS_TELCO.md", "RESULTS_TELCO.md", "All Telco numbers from notebook 02 (data, CV grid, test table at 0.5 and at the CV threshold, out-of-fold threshold curve, importance).")
copy("figures/ANN_architecture.png", "ANN_architecture.png", "Both 10-step pipelines and the two tuned networks with hand-counted parameters, plus a one-neuron inset.")

# ------------------------------- KSE -------------------------------
raw = pd.read_csv("data/KSE100_merged.csv")[["Date", "Close"]]
raw["Date"] = pd.to_datetime(raw["Date"], dayfirst=True)
close = raw.sort_values("Date").drop_duplicates("Date").ffill().dropna()
close = close[close["Date"].dt.dayofweek < 5]                      # same cleaning as notebook 01
test_start, test_end = [pd.Timestamp(s) for s in ks["test_range"].split(" -> ")]

f, ax = fig()
ax.plot(close["Date"], close["Close"], color=BLUE, lw=1.3)
ax.axvspan(test_start, test_end, color=ORANGE, alpha=0.15, label="TEST (last 10%)")
ax.axhline(ks["dev_max_close"], color=RED, ls="--", lw=1.3, label=f"highest Close in DEV ({ks['dev_max_close']:,.0f})")
ax.set_title("KSE-100 Close, 2004 – 2026"); ax.set_ylabel("Index points"); ax.legend(loc="upper left")
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
save("kse_01_close_over_time.png", "KSE-100 daily Close 2004-2026 (cleaned), TEST period shaded, red line = highest Close seen in DEV.")

st = pd.read_csv(f"{K}/stationarity.csv")
f, ax = plt.subplots(figsize=(13.33, 1.6 + 0.9 * len(st))); ax.axis("off")
cells = [[r["series"], f"{r['ADF_p']:.3f}", r["ADF"], f"{r['KPSS_p']:.3f}", r["KPSS"]] for _, r in st.iterrows()]
tab = ax.table(cellText=cells, colLabels=["Series", "ADF p", "ADF verdict", "KPSS p", "KPSS verdict"], loc="center", cellLoc="center",
               colWidths=[0.32, 0.14, 0.2, 0.14, 0.2])
tab.auto_set_font_size(False); tab.set_fontsize(17); tab.scale(1, 2.6)
for (r, c), cell in tab.get_celld().items():
    if r == 0: cell.set_text_props(weight="bold", color="white"); cell.set_facecolor(BLUE)
    elif c in (2, 4): cell.set_facecolor("#e3f2e8" if cell.get_text().get_text() == "stationary" else "#fbe4e1")
ax.set_title("Stationarity tests (ADF: p < 0.05 = stationary · KPSS: p < 0.05 = NOT stationary)", fontsize=17, pad=10)
save("kse_02_stationarity_table.png", "ADF and KPSS p-values and verdicts for raw Close and its differences (why d = 1).")

folds = pd.read_csv(f"{K}/cv_folds.csv", parse_dates=["train_start", "train_end", "val_start", "val_end"])
f, ax = fig()
for _, r in folds.iterrows():
    ax.barh(r["fold"], r["train_end"] - r["train_start"], left=r["train_start"], color=BLUE, height=0.6, label="train (80%)" if r["fold"] == 1 else None)
    ax.barh(r["fold"], r["val_end"] - r["val_start"], left=r["val_start"], color=ORANGE, height=0.6, label="validation (20%)" if r["fold"] == 1 else None)
ax.barh(11.2, test_end - test_start, left=test_start, color=GREY, height=0.6, label="TEST (never used in CV)")
ax.set_yticks(list(range(1, 11)) + [11.2], [f"fold {i}" for i in range(1, 11)] + ["TEST"]); ax.invert_yaxis()
ax.set_title("Expanding-window 10-fold CV on DEV (80/20 inside each fold)"); ax.legend(loc="upper right")
save("kse_03_cv_folds.png", "The 10 expanding-window CV folds on DEV (train 80% / validation 20% each) and the held-out TEST block.")

lc = pd.read_csv(f"{K}/learning_curve_tuned.csv")
f, ax = fig()
ax.plot(lc["epoch"], lc["train_loss"], color=BLUE, lw=2.2, label="train")
ax.plot(lc["epoch"], lc["val_loss"], color=ORANGE, lw=2.2, label="validation (last 10% of DEV)")
b = ks["best_ann"]
ax.set_title(f"Learning curve — tuned KSE ANN ({b['units1']}-{b['units2']}, dropout {b['dropout']:g}, lr {b['lr']:g})")
ax.set_xlabel("epoch"); ax.set_ylabel("MSE (scaled)"); ax.legend()
save("kse_04_learning_curve_tuned.png", "Train vs validation loss of the tuned KSE ANN; early stopping keeps the best epoch.")

pr = pd.read_csv(f"{K}/predictions.csv", parse_dates=["Date"])
order = "ARIMA(%d,%d,%d)" % tuple(ks["arima_order"])
f, ax = fig()
ax.plot(pr["Date"], pr["Actual"], color="black", lw=2.2, label="actual")
ax.plot(pr["Date"], pr["ARIMA"], color=BLUE, lw=1.3, label=order)
ax.plot(pr["Date"], pr["ANN"], color=ORANGE, lw=1.6, label="tuned ANN")
ax.axhline(ks["dev_max_close"], color=RED, ls="--", lw=1.5, label=f"max training (DEV) price {ks['dev_max_close']:,.0f}")
ax.set_title("TEST: next-day Close, actual vs predicted"); ax.set_ylabel("Index points"); ax.legend(loc="upper left")
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
save("kse_05_actual_vs_predicted.png", "TEST actual Close vs ARIMA and tuned-ANN forecasts; the ANN flattens once prices pass the DEV maximum (red line).")

f, ax = fig()
ax.plot(pr["Date"], pr["ANN_error"], color=ORANGE, lw=1.2, label=f"tuned ANN (RMSE {np.sqrt((pr['ANN_error']**2).mean()):,.0f})")
ax.plot(pr["Date"], pr["ARIMA_error"], color=BLUE, lw=1.2, label=f"{order} (RMSE {np.sqrt((pr['ARIMA_error']**2).mean()):,.0f})")
ax.axhline(0, color="black", lw=1)
ax.set_title("TEST residuals (actual − forecast)"); ax.set_ylabel("Index points"); ax.legend(loc="upper left")
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
save("kse_06_residuals.png", "TEST residuals over time: ARIMA stays centred on 0, the ANN drifts positive (under-predicts) as prices rise.")

fi = pd.read_csv(f"{K}/feature_importance.csv", index_col=0)["RMSE_increase"].sort_values()
f, ax = fig()
ax.barh(fi.index, fi.values, color=BLUE)
for i, v in enumerate(fi.values): ax.text(v, i, f" {v:,.0f}", va="center", fontsize=15)
ax.set_title("Permutation importance — tuned KSE ANN (RMSE increase on TEST)"); ax.set_xlabel("RMSE increase (index points)")
save("kse_07_permutation_importance.png", "How much TEST RMSE rises when each input is shuffled; today's Close matters most.")

# ------------------------------- Telco -------------------------------
cd = pd.read_csv(f"{T}/clean_data.csv")
counts = cd["Churn"].value_counts().sort_index()
f, ax = fig()
bars = ax.bar(["Stay (0)", "Churn (1)"], counts.values, color=[BLUE, ORANGE], width=0.55)
for bar, v in zip(bars, counts.values): ax.text(bar.get_x() + bar.get_width() / 2, v, f"{v:,}\n({v / counts.sum():.1%})", ha="center", va="bottom", fontsize=17)
ax.set_ylim(0, counts.max() * 1.2); ax.set_title(f"Telco churn class balance ({counts.sum():,} customers)"); ax.set_ylabel("customers")
save("telco_01_class_balance.png", "Stay vs churn counts: 26.5% churn, so the classes are imbalanced (hence class weights, F1 and ROC-AUC).")

cols = ["Contract", "InternetService", "PaymentMethod", "TechSupport", "OnlineSecurity", "Dependents"]
f, axes = plt.subplots(2, 3, figsize=(13.33, 7.5))
for ax, c in zip(axes.ravel(), cols):
    r = cd.groupby(c)["Churn"].mean().sort_values()
    ax.barh([s.replace(" (automatic)", " (auto)") for s in r.index], r.values, color=ORANGE)
    ax.axvline(cd["Churn"].mean(), color="black", ls="--", lw=1)
    for i, v in enumerate(r.values): ax.text(v, i, f" {v:.0%}", va="center", fontsize=13)
    ax.set_title(c, fontsize=17); ax.set_xlim(0, 0.6); ax.tick_params(labelsize=12); ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
f.suptitle("Churn rate by category (dashed line = overall 26.5%)", fontsize=20)
save("telco_02_churn_by_category.png", "Churn rate per category for six key columns; month-to-month, fiber, electronic check, no support and no dependents stand out.")

lc = pd.read_csv(f"{T}/learning_curve_tuned.csv")
b = ts["best_ann"]
f, ax = fig()
ax.plot(lc["epoch"], lc["train_loss"], color=BLUE, lw=2.2, label="train")
ax.plot(lc["epoch"], lc["val_loss"], color=ORANGE, lw=2.2, label="validation (10% of train)")
ax.set_title(f"Learning curve — tuned Telco ANN ({b['units1']:.0f}-{b['units2']:.0f}, dropout {b['dropout']:g}, lr {b['lr']:g})")
ax.set_xlabel("epoch"); ax.set_ylabel("binary cross-entropy (class-weighted)"); ax.legend()
save("telco_03_learning_curve_tuned.png", "Train vs validation loss of the tuned Telco ANN; early stopping keeps the best epoch.")

tp = pd.read_csv(f"{T}/test_predictions.csv")
f, ax = plt.subplots(figsize=(13.33, 7.5))
for name, col, color in [("Logistic Regression", "logit_probability", BLUE), ("Tuned ANN", "probability", ORANGE)]:
    fpr, tpr, _ = roc_curve(tp["actual"], tp[col])
    ax.plot(fpr, tpr, color=color, lw=2.4, label=f"{name} (AUC {roc_auc_score(tp['actual'], tp[col]):.3f})")
ax.plot([0, 1], [0, 1], "k--", lw=1, label="coin flip (AUC 0.5)")
ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate"); ax.set_title("ROC curve on TEST (1,409 customers)"); ax.legend(loc="lower right")
ax.set_aspect("equal")
save("telco_04_roc_curve.png", "TEST ROC curves: tuned ANN and Logistic Regression are practically identical (AUC 0.850 vs 0.849).")

t_star = ts["best_f1_threshold"]
cm = confusion_matrix(tp["actual"], (tp["probability"] >= t_star).astype(int))
f, ax = plt.subplots(figsize=(13.33, 7.5))
ConfusionMatrixDisplay(cm, display_labels=["Stay", "Churn"]).plot(ax=ax, colorbar=False, cmap="Blues", text_kw={"fontsize": 28})
ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
ax.set_title(f"Confusion matrix — tuned ANN @ {t_star:.2f} (threshold chosen on CV)")
save("telco_05_confusion_matrix_055.png", f"TEST confusion matrix of the tuned ANN at the CV-chosen threshold {t_star:.2f} (TN, FP, FN, TP).")

cv = pd.read_csv(f"{T}/threshold_curve.csv")
f, ax = fig()
for m, color in [("precision", BLUE), ("recall", ORANGE), ("F1", GREEN)]:
    ax.plot(cv["threshold"], cv[m], marker="o", ms=6, lw=2.2, color=color, label=m)
ax.axvline(0.5, color=GREY, ls=":", lw=1.5, label="default 0.5")
ax.axvline(t_star, color="black", ls="--", lw=1.5, label=f"best CV F1 at {t_star:.2f}")
ax.set_xlabel("threshold"); ax.set_ylabel("score (out-of-fold, 80% train)"); ax.set_ylim(0, 1.02)
ax.set_title("Threshold choice on out-of-fold CV predictions (not on TEST)"); ax.legend(loc="lower left")
save("telco_06_threshold_plot.png", "Precision / recall / F1 vs threshold on out-of-fold CV predictions; F1 peaks at 0.55, which is then applied to TEST once.")

g = pd.read_csv(f"{T}/feature_importance_grouped.csv", index_col=0)["AUC_drop"].sort_values()
f, ax = fig()
ax.barh(g.index, g.values, color=[ORANGE if v > 0.004 else GREY for v in g.values])
for i, v in enumerate(g.values): ax.text(max(v, 0), i, f" {v:.3f}", va="center", fontsize=12)
ax.tick_params(axis="y", labelsize=13)
ax.set_title("Permutation importance per original column (summed ROC-AUC drop on TEST)"); ax.set_xlabel("ROC-AUC drop")
save("telco_07_feature_importance_grouped.png", "Summed ROC-AUC drop per original column; tenure, Dependents and Contract drive the predictions.")

# ------------------------------- ASSETS.md + self-check -------------------------------
with open(f"{A}/ASSETS.md", "w", encoding="utf-8") as fh:
    fh.write("# Slide assets\n\nGenerated by `make_slides_assets.py` from the outputs of notebooks 01 and 02. PNGs are 16:9 (2000 × 1125 px), except `ANN_architecture.png` (4800 × 2700) and the stationarity table (a wide strip).\n\n")
    fh.write("| File | What it shows |\n|---|---|\n")
    fh.writelines(f"| `{n}` | {d} |\n" for n, d in assets)
missing = [n for n, _ in assets if not os.path.exists(f"{A}/{n}")]
assert not missing, missing
print(len(assets), "assets written to", A)
