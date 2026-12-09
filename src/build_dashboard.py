"""Build slides/dashboard/index.html: one offline file with Plotly, CSS, JS and data inlined.
Reads only saved outputs (no retraining). Run from the project folder:  python src/build_dashboard.py
Needs src/vendor/plotly.min.js (not in git): npm pack plotly.js-dist-min, or download it once from the Plotly releases.
"""
import json, os
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

D = "slides/dashboard"
os.makedirs(f"{D}/data", exist_ok=True)

# ---------- KSE: test predictions (Date = the day being predicted) ----------
k = pd.read_csv("results/kse/predictions.csv")
ks = json.load(open("results/kse/summary.json"))
kr = pd.read_csv("results/kse/test_results.csv").set_index("Model")
kse = {"date": k.Date.tolist(), "actual": k.Actual.round(2).tolist(),
       "arima": k.ARIMA.round(2).tolist(), "ann": k.ANN.round(2).tolist(),
       "dev_max": ks["dev_max_close"], "dm_stat": ks["dm_stat"], "dm_p": ks["dm_p"],
       "metrics": {m: {c: float(kr.loc[row, c]) for c in ["RMSE", "MAE", "MAPE_%", "R2"]}
                   for m, row in [("ARIMA(1,1,2)", "ARIMA(1, 1, 2)"), ("Tuned ANN", "Tuned ANN")]}}

# ---------- Telco: test labels and probabilities ----------
t = pd.read_csv("results/telco/test_predictions.csv")
tr = pd.read_csv("results/telco/test_results.csv").set_index("Model")
imp = pd.read_csv("results/telco/feature_importance_grouped.csv", index_col=0)["AUC_drop"].sort_values()
telco = {"y": t.actual.tolist(), "ann": t.probability.round(6).tolist(), "lr": t.logit_probability.round(6).tolist(),
         "importance": {"feature": imp.index.tolist(), "auc_drop": imp.round(5).tolist()},
         "metrics": {"Logistic Regression @0.50": tr.loc["Logistic Regression", ["ROC_AUC", "Recall", "F1"]].to_dict(),
                     "Tuned ANN @0.55": tr.loc["Tuned ANN @ 0.55 (CV threshold)", ["ROC_AUC", "Recall", "F1"]].to_dict()}}

# ---------- sanity check: recompute from raw predictions, stop if anything differs ----------
rmse = lambda a: float(np.sqrt(np.mean((k.Actual - k[a]) ** 2)))
y, p = t.actual.values, t.probability.values
pred = (p >= 0.55).astype(int)
tp, fp = int(((pred == 1) & (y == 1)).sum()), int(((pred == 1) & (y == 0)).sum())
fn, tn = int(((pred == 0) & (y == 1)).sum()), int(((pred == 0) & (y == 0)).sum())
P, R = tp / (tp + fp), tp / (tp + fn)
checks = [("KSE ARIMA RMSE", rmse("ARIMA"), 2211.5, 0.1), ("KSE ANN RMSE", rmse("ANN"), 3735.9, 0.1),
          ("Telco TN", tn, 758, 0), ("Telco FP", fp, 277, 0), ("Telco FN", fn, 79, 0), ("Telco TP", tp, 295, 0),
          ("Telco precision", P, 0.516, 5e-4), ("Telco recall", R, 0.789, 5e-4),
          ("Telco F1", 2 * P * R / (P + R), 0.624, 5e-4), ("Telco accuracy", (tp + tn) / len(y), 0.747, 5e-4),
          ("Telco ANN AUC", roc_auc_score(y, p), 0.850, 5e-4), ("Telco LR AUC", roc_auc_score(y, t.logit_probability), 0.849, 5e-4)]
print(f"{'check':18}{'recomputed':>14}{'expected':>12}")
for name, got, exp, tol in checks:
    print(f"{name:18}{got:>14,.4f}{exp:>12,}  {'OK' if abs(got - exp) <= tol else 'MISMATCH'}")
assert all(abs(g - e) <= tol for _, g, e, tol in checks), "sanity check failed - not building"
assert len(k) == 563 and len(t) == 1409

# ---------- write data files + inline everything into one HTML ----------
for name, obj in [("kse", kse), ("telco", telco)]:
    json.dump(obj, open(f"{D}/data/{name}.json", "w"))
k[["Date", "Actual", "ARIMA", "ANN"]].to_csv(f"{D}/data/kse_test_predictions.csv", index=False)
t[["customerID", "actual", "probability", "logit_probability"]].rename(
    columns={"probability": "ann_probability", "logit_probability": "lr_probability"}).to_csv(f"{D}/data/telco_test_predictions.csv", index=False)

html = open("src/dashboard_template.html", encoding="utf-8").read()
html = html.replace("/*PLOTLY*/", open("src/vendor/plotly.min.js", encoding="utf-8").read().replace("</script", "<\\/script"))
html = html.replace("/*DATA*/", "const KSE = " + json.dumps(kse) + ";\nconst TELCO = " + json.dumps(telco) + ";")
open(f"{D}/index.html", "w", encoding="utf-8").write(html)
print(f"wrote {D}/index.html ({os.path.getsize(f'{D}/index.html') / 1e6:.1f} MB)")
