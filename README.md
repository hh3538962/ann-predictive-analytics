# ANN for Predictive Analytics: regression and classification

*Mohammad Hassan · Predictive Analytics course project, 2026*

## Key findings

- **KSE-100 forecasting: ARIMA(1,1,2) beat the ANN.** Test RMSE was 2,211 vs 3,736 (Diebold-Mariano p < 0.001). The test-period prices went far above anything the network saw in training, and it could not extrapolate.
- **Telco churn: the ANN tied logistic regression on ranking** (ROC-AUC 0.850 vs 0.849). **It caught more churners:** at the same 0.5 threshold, recall was 0.834 vs 0.778, with slightly lower precision.
- **Lesson:** on small tabular or univariate data, a well-chosen classical model is a strong baseline. Each ANN was tuned with 10-fold CV on training data only and scored on the test set once.

A course project (Predictive Analytics, semester 7) that tests feed-forward neural networks on two problems against a classical baseline:

| Task | Data | ANN | Baseline |
|---|---|---|---|
| **Regression**: next-day close of the KSE-100 index | 5,627 trading days, 2004–2026 | 64-32 ReLU, linear output | ARIMA(1,1,2) |
| **Classification**: will a customer churn? | 7,043 telecom customers | 64-32 ReLU, sigmoid output | Logistic regression |

Both ANNs were tuned with 10-fold cross-validation on training data only. The test sets were scored once, at the end.

![Pipelines and tuned networks](figures/ANN_architecture.png)

## Results in detail

**1. KSE-100: ARIMA beat the ANN.**

| Model (test, 563 days) | RMSE | MAE | MAPE | R² | Direction accuracy |
|---|---|---|---|---|---|
| **ARIMA(1,1,2)** | **2,211.5** | **1,391.0** | **0.99 %** | **0.996** | **56.7 %** |
| Tuned ANN | 3,735.9 | 2,953.9 | 2.05 % | 0.989 | 46.2 % |

- The difference is significant: Diebold-Mariano DM = −11.65, p < 0.001.
- **Why:** the index more than doubled during the test period. In training, the highest close was 78,810. In testing, the index went as high as 189,167.
- A network fed raw prices cannot extrapolate beyond the range it was trained on, so it lags behind a rising market (shaded region below). ARIMA models day-to-day *changes*, so the price level does not limit it.
- For reference, simply predicting "tomorrow = today" (a random walk) gives an RMSE of 2,178.9. That is about as good as ARIMA, which is typical for a stock index.

![KSE-100 actual vs predicted](slides/kse_05_actual_vs_predicted.png)

**2. Telco churn: the ANN tied logistic regression on AUC, but caught more churners.**

| Model (test, 1,409 customers) | Threshold | ROC-AUC | Recall | Precision | F1 |
|---|---|---|---|---|---|
| Logistic regression | 0.50 | 0.849 | 0.778 | 0.511 | 0.617 |
| Tuned ANN | 0.50 | 0.850 | **0.834** | 0.495 | 0.622 |
| Tuned ANN | 0.55 (chosen by CV) | 0.850 | 0.789 | 0.516 | **0.624** |

- **Ranking quality is a tie:** AUC 0.850 vs 0.849, and the cross-validation AUCs are 0.8589 vs 0.8591.
- **More churners caught:** at the same 0.5 threshold, the ANN finds 83 % of churners against 78 % for logistic regression, at slightly lower precision.
- The ANN's 0.55 threshold was chosen from out-of-fold training predictions, not from the test set. Logistic regression's threshold was not tuned.
- **Strongest churn drivers** (permutation importance): tenure, having dependents, and contract type.

![ROC curves](slides/telco_04_roc_curve.png)

**Takeaway:** on small tabular and univariate problems, a well-chosen classical model is hard to beat. A neural network needs the right inputs (e.g. returns rather than price levels) before its extra flexibility pays off.

## Repository layout

```
notebooks/   00 data exploration, 01 KSE-100 regression, 02 Telco classification (executed, outputs saved)
data/        Telco dataset + README with how to download the KSE-100 history (not redistributed)
results/     RESULTS_KSE.md, RESULTS_TELCO.md, and CSV/JSON tables for every number above
figures/     charts saved by the notebooks, plus the architecture diagram
slides/      slide-sized charts, ANN_EXPLAINED.md (method notes + viva Q&A), dashboard/ (offline interactive page)
src/         KSE data converter, plus scripts that rebuild the architecture figure, slide charts and dashboard from results/
```

The interactive dashboard, `slides/dashboard/index.html`, is a single offline file: download it and open it in a browser. It has:

- KSE charts with a range slider
- a churn threshold slider with a live confusion matrix
- a worked backpropagation example

## How to run

```bash
python -m venv .venv && .venv\Scripts\activate        # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m ipykernel install --user --name ann-pa
```

1. **Get the KSE-100 data** (not included in this repo). Download the daily history from Investing.com and convert it, from the repo root:
   ```bash
   python src/prepare_kse_data.py "Karachi 100 Historical Data.csv"
   ```
   This writes `data/KSE100_merged.csv`, the file notebooks 00 and 01 load. They stop with a clear message if it is missing. Step-by-step instructions and the expected columns are in [data/README.md](data/README.md). Notebook 02 (Telco) needs no download.
2. Run the notebooks in order **from the `notebooks/` folder** (they use paths relative to it). They write to `figures/` and `results/`. For example, headless:
   ```bash
   cd notebooks
   jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=ann-pa --ExecutePreprocessor.timeout=-1 01_ANN_Regression_KSE100.ipynb
   ```
3. Then, from the repo root:
   ```bash
   python src/make_architecture_figure.py
   python src/make_slides_assets.py
   ```

Everything runs on CPU. Random seeds are fixed, so reruns reproduce the numbers above.

## Data credits

- **KSE-100 index**: daily open/high/low/close/volume for the Pakistan Stock Exchange KSE-100 index, 2004–2026, downloaded from [Investing.com](https://www.investing.com/indices/karachi-100-historical-data). The raw series is not redistributed here (see [data/README.md](data/README.md)). The repo keeps only model results, including the actual closes for the 563 test days.
- **Telco Customer Churn**: IBM sample dataset (the 33-column IBM Cognos Analytics version, also distributed on Kaggle). Only the 21 standard columns are used. The columns that give the answer away (Churn Value, Churn Score, Churn Reason, CLTV) are excluded.

## License

The code and documentation in this repository are released under the [MIT License](LICENSE), © 2026 Mohammad Hassan.

The datasets are not covered by it:
- The Telco Customer Churn dataset keeps IBM's original terms.
- The KSE-100 data remains subject to Investing.com's terms of use.
