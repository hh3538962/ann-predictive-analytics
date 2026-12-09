# ANN Explained — lecture notes and viva guide

All numbers below come from the real runs in `RESULTS_KSE.md` and `RESULTS_TELCO.md`
(notebooks `01_ANN_Regression_KSE100.ipynb` and `02_ANN_Classification_TelcoChurn.ipynb`).

**Our two projects in one line each**
- **KSE-100 (regression):** predict tomorrow's Close from today's Close plus 4 lags. The tuned ANN (64-32, dropout 0, lr 0.0005) reaches test RMSE **3,736** points. ARIMA(1,1,2) reaches **2,211** (for reference, a random walk "tomorrow = today" gets 2,179). The ANN loses, and the Diebold-Mariano test says the gap is significant (DM = −11.65, p ≈ 3×10⁻²⁸).
- **Telco (classification):** predict churn. The tuned ANN (64-32, dropout 0.3, lr 0.0005) reaches test ROC-AUC **0.850**, against **0.849** for Logistic Regression. It is effectively a tie: the ANN has higher recall (0.834 vs 0.778) and slightly lower precision.

---

## 1. ANN basics

### Neuron
A neuron takes inputs `x₁…xₙ`, multiplies each by a **weight**, adds a **bias**, and passes the result through an **activation function**:

```
z = w₁x₁ + w₂x₂ + … + wₙxₙ + b      (weighted sum)
a = f(z)                             (activation)
```
**Worked example:** x = (1.0, −0.5), w = (0.8, 0.4), b = 0.1
→ z = 0.8·1.0 + 0.4·(−0.5) + 0.1 = 0.7
→ ReLU(0.7) = 0.7, sigmoid(0.7) = 1/(1+e^−0.7) = 0.668

- **Weights** say how strongly each input pushes the neuron. **Biases** shift the threshold at which the neuron "fires".
- Both are **learned** from data. Together they are the model's **parameters**.

### Activation functions
| Function | Formula | Range | Where we use it | Why |
|---|---|---|---|---|
| **ReLU** | max(0, z) | [0, ∞) | both hidden layers, both projects | cheap, and its gradient is 1 for z > 0, so it does not vanish |
| **Sigmoid** | 1/(1+e^−z) | (0, 1) | Telco output | turns a score into a probability |
| **Linear** | z | (−∞, ∞) | KSE output | a price can be any real number |

**Vanishing gradients:** sigmoid's slope is at most 0.25, and it is near 0 for large |z|. Backpropagation multiplies slopes layer by layer, so in deep sigmoid networks the gradients reaching the early layers shrink towards 0 and those layers stop learning.
ReLU's slope is exactly 1 for positive inputs, which avoids this. That is why ReLU is the default for hidden layers. Its weakness is "dead ReLUs": a neuron whose z is always negative outputs 0 and gets no gradient.

### Layers and the forward pass
- **Input layer:** just the features (5 for KSE, 40 encoded columns for Telco).
- **Hidden layers:** Dense layers, where every neuron sees every output of the previous layer. Ours are Dense(units1, ReLU) → Dropout → Dense(units1/2, ReLU).
- **Output layer:** 1 linear neuron (KSE) or 1 sigmoid neuron (Telco).
- **Forward pass:** compute layer by layer from input to output. In matrix form, `a⁽ˡ⁾ = f(W⁽ˡ⁾ a⁽ˡ⁻¹⁾ + b⁽ˡ⁾)`.

### Loss
The loss is one number saying how wrong the predictions are.
- **MSE** (KSE): mean of (y − ŷ)². Example: errors of 1 and 3 give (1 + 9)/2 = 5.
- **Binary cross-entropy** (Telco): −[y·ln p + (1−y)·ln(1−p)]. Example: a churner (y = 1) predicted p = 0.8 costs −ln 0.8 = 0.22; predicted p = 0.2 costs −ln 0.2 = 1.61. Confident wrong answers are punished hard.

### Backpropagation and gradient descent
- **Backpropagation** uses the chain rule to compute ∂Loss/∂w for **every** weight in one backward sweep: how much the loss would change if that weight moved a little.
- **Gradient descent** moves each weight a small step against its gradient: `w ← w − η · ∂L/∂w`, where η is the **learning rate**.
  Example: w = 0.5, gradient = 2, η = 0.001 → w = 0.5 − 0.002 = 0.498.
- **Adam** (our optimizer) is gradient descent with two upgrades. **Momentum** keeps a running average of past gradients, which smooths noisy steps. A **per-weight adaptive step size** divides by a running average of squared gradients, so weights with large, noisy gradients take smaller steps. It works well with little tuning, which is why it is the default.
- **Learning rate:** too large and the loss jumps around or diverges; too small and training is slow and may stop early. Our grid tried 0.001 and 0.0005, and 0.0005 won in both projects.

### Epoch vs batch vs iteration
- **Batch** = the rows used for one weight update (we use 32).
- **Iteration** = one update = one batch.
- **Epoch** = one full pass over the training rows.
- **Example (Telco final model):** 5,634 training rows, 10% held out by `validation_split` → about 5,070 rows to fit, so 5,070 / 32 ≈ 159 iterations per epoch. For KSE, 5,064 DEV rows give about 4,558 fitting rows and ≈ 143 iterations per epoch.

### Weight initialization
Weights start as small random numbers (Keras default: **Glorot uniform**, scaled by layer size so the signal neither explodes nor dies). Biases start at 0.
They must not all start equal, or every neuron in a layer would learn the same thing (the "symmetry" problem). We fix the seed (42), so every run starts from the same weights and results are reproducible.

### Overfitting, dropout, early stopping
- **Overfitting:** the model memorizes training noise. Training loss keeps falling while validation loss rises.
- **Dropout (p):** during training, each neuron of the layer is switched off with probability p at every step. The network cannot rely on any single neuron, so it learns redundant, more general features. At prediction time all neurons are on (Keras rescales automatically).
  - In our runs dropout **hurt KSE** (the best had dropout 0; dropout 0.3 raised CV RMSE from 318 to 1,206).
  - It **barely mattered for Telco** (best had dropout 0.3, but every config is within 0.004 AUC).
- **Early stopping:** we watch the validation loss (the last 10% of the training rows) and stop after **10 epochs without improvement** (patience). The weights from the best epoch are restored. It is cheap regularization and saves time.

### Universal approximation theorem
A network with **one hidden layer** and enough neurons, using a non-linear activation, can approximate **any continuous function on a bounded input range** as closely as we want.
- **What it does NOT promise:** that gradient descent will find those weights, that the data is enough, or anything **outside the training range**.
- That last point is exactly why our KSE ANN fails: TEST prices go up to 189,167, while the highest DEV price is 78,810.

---

## 2. ANN hyperparameters — the "p, d, q" of a neural network

ARIMA is configured by (p, d, q) and a Random Forest by (n_trees, max_depth). An ANN has these knobs:

| Hyperparameter | Our values | What it does | Increase → | Decrease → |
|---|---|---|---|---|
| Number of hidden layers | 2 | depth: how many feature transformations are stacked | more complex patterns, harder to train, overfits | simpler, may underfit |
| units1 (units2 = units1/2) | grid {16, 64} | width: capacity per layer | more capacity; **64 won both** | underfits (16-8 was much worse on KSE: CV RMSE 926 vs 318) |
| Activation | ReLU hidden | shape of the non-linearity | — | — |
| Dropout | grid {0, 0.3} | regularization | less overfitting, but noisier training (bad for KSE) | more overfitting risk |
| Learning rate | grid {0.001, 0.0005} | step size of Adam | faster but unstable | stable but slow |
| Batch size | 32 | rows per update | smoother, faster per epoch, sometimes generalizes worse | noisier, slower |
| Epochs (max) | 100 in CV, 200 final | training length | longer (early stopping caps it) | may stop before converging |
| Patience | 10 | how long to wait for improvement | trains longer | stops early |
| Optimizer | Adam | update rule | — | — |
| Loss | MSE / BCE | what "wrong" means | — | — |
| Class weights (Telco) | balanced (0.68 / 1.89) | cost of each class's mistakes | recall up, precision down | the reverse |
| Decision threshold (Telco) | 0.5, or 0.55 chosen on CV (best out-of-fold F1) | probability cut-off | precision up, recall down | the reverse |

---

## 3. Parameters vs hyperparameters

- **Parameters** are learned by training (weights, biases). We never set them by hand.
- **Hyperparameters** are chosen *before* training (layers, units, dropout, learning rate, ...). We choose them by cross-validation.

A Dense layer has **inputs × units weights + units biases**.

**KSE tuned network (5 → 64 → 32 → 1):**
| Layer | Weights | Biases | Total |
|---|---|---|---|
| Hidden 1 (64 ReLU) | 5 × 64 = 320 | 64 | **384** |
| Dropout | 0 | 0 | 0 |
| Hidden 2 (32 ReLU) | 64 × 32 = 2,048 | 32 | **2,080** |
| Output (1 linear) | 32 × 1 = 32 | 1 | **33** |
| **Total** | | | **2,497** |

**Telco tuned network (40 → 64 → 32 → 1):**
| Layer | Weights | Biases | Total |
|---|---|---|---|
| Hidden 1 (64 ReLU) | 40 × 64 = 2,560 | 64 | **2,624** |
| Dropout (0.3) | 0 | 0 | 0 |
| Hidden 2 (32 ReLU) | 64 × 32 = 2,048 | 32 | **2,080** |
| Output (1 sigmoid) | 32 × 1 = 32 | 1 | **33** |
| **Total** | | | **4,737** |

For comparison, Logistic Regression on Telco has 40 weights + 1 bias = **41 parameters**, and it matches the 4,737-parameter ANN.

---

## 4. Regression vs classification in our notebooks

| | KSE-100 (regression) | Telco (classification) |
|---|---|---|
| Target | tomorrow's Close (a number) | Churn 0/1 |
| Output layer | 1 neuron, **linear** | 1 neuron, **sigmoid** (probability) |
| Loss | **MSE** | **binary cross-entropy** |
| Metrics | RMSE, MAE, MAPE, R², Directional Accuracy | Accuracy, Precision, Recall, F1, ROC-AUC, confusion matrix |
| Scaling | StandardScaler on features **and target** (prices are huge) | StandardScaler on 4 numeric columns; one-hot for the rest; target is already 0/1 |
| Imbalance | not applicable | 26.5% churn → class weights 0.68 (stay) / 1.89 (churn) |
| Threshold | none | 0.5 by default; the threshold is chosen on out-of-fold CV predictions (best F1 at 0.55), never on test |
| Split | chronological (time order) | stratified random |
| CV | expanding-window, 10 folds | StratifiedKFold, 10 folds |

**Why scale the KSE target?** The network starts with small weights, so its first outputs are near 0. A target of 40,000 would create enormous gradients. Scaling the target to mean 0 and std 1 keeps the loss in a range Adam handles well. Predictions are converted back with `inverse_transform` before any metric.

---

## 5. Every choice — WHY, and why not the alternatives

| Choice | Why | Why not the alternative |
|---|---|---|
| **Raw Close + 4 lags** (KSE) | simple and honest: "can the last 5 prices predict tomorrow?"; directly comparable with ARIMA and the random-walk reference; no leakage | **More lags:** PACF shows almost no extra structure, so more inputs add noise and parameters. **Returns:** statistically cleaner (stationary) and the ANN would not have to extrapolate, but this assignment compares on raw prices. Returns are the #1 improvement (§10) |
| **StandardScaler** | handles any range, centers at 0 (good for ReLU and Adam), and is not distorted by the bounds the way MinMax is | **MinMax** squeezes into [0, 1] using min and max. One outlier compresses everything else, and new data above the training max lands > 1, which is the same extrapolation problem in another form |
| **One-hot** (Telco) | categories have no order; each category gets its own weight | **Label encoding** (0, 1, 2) invents a fake order and distance ("Two year" = 2 × "One year") |
| **Class weights** | no fake data; works inside every CV fold; one line of code | **SMOTE** creates synthetic churners by interpolation. That is slower, must be applied inside each fold only (otherwise leakage), and can create unrealistic customers. **Undersampling** throws data away |
| **ARIMA order on DEV only** | the test set must not influence any choice, or the test score is optimistic | choosing p, q on all data leaks the test period into model selection |
| **ARIMA on raw Close (d = 1)** | the same target and units as the ANN and the random walk, so the RMSEs are directly comparable | **log Close** would be statistically cleaner (KPSS on point changes fails because volatility grows with the level), but its errors would be in % and would need back-transformation |
| **Logistic Regression as the Telco baseline** | it is literally one neuron with a sigmoid; if a 4,737-parameter ANN cannot beat it, the extra complexity is not worth it | tree models are possible, but less directly comparable |
| **Early stopping** | stops automatically at the best validation epoch | a fixed epoch count would under- or over-train |
| **Dropout grid {0, 0.3}** | tests whether regularization helps | — |

---

## 6. Validation

### KSE: 90/10 hold-out plus expanding-window CV
```
time ->   |---------------- DEV (90%) 2004-01-07 .. 2024-06-27 ----------------|-- TEST (10%) --|
fold 1    TTTTV                                                                 2024-06-28 .. 2026-10-01
fold 2    TTTTTTTTVV
...
fold 10   TTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTVVVVVVVVVVVVVV
```
- **DEV** = 5,064 days, used for everything (fitting, tuning, ARIMA order). **TEST** = 563 days, used **once**.
- Fold *k* uses the first *k*/10 of DEV. The first 80% of that window trains and the last 20% validates (fold 1: 404 train / 102 validation days; fold 10: 4,051 / 1,013).
- **Why not shuffled K-Fold?** It would train on 2020 and validate on 2010. Those are future data predicting the past, which is impossible in real life and makes the scores too optimistic. Neighbouring days are also nearly identical, so shuffling puts near-copies of validation days into training.

### Telco: stratified 80/20 plus StratifiedKFold(10)
- Customers are independent, so random splits are fine.
- **Stratified** keeps 26.5% churners in every part, so each fold's AUC is comparable.
- Train 5,634 / test 1,409. The test set is touched once.

### Data leakage, and how we prevent it
Leakage = information from the evaluation data reaching training. We prevent it in four ways:
1. **Scalers, encoders and class weights are re-fit on each training part only** (inside `fit_ann` and the sklearn pipeline).
2. **Time order is respected** for KSE, and each feature uses only today or earlier.
3. **The ARIMA order is chosen on DEV only.**
4. **Telco target-leak columns are removed:** Churn Value, Churn Score, Churn Reason, CLTV. The sanity check would stop the notebook if the test AUC were above 0.95. It is 0.850.

---

## 7. ARIMA

- **AR(p):** tomorrow depends on the last *p* values (of the differenced series).
- **I(d):** difference *d* times to remove the trend (d = 1 means model daily changes).
- **MA(q):** tomorrow depends on the last *q* forecast errors (shocks).
- **Our model: ARIMA(1, 1, 2) with drift**, chosen by **AIC** among all p, q ∈ {0..3} on DEV only. AIC = 73,019.6. Runners-up: (1,1,0) 73,021.8 and (0,1,1) 73,022.4. These are within 3 AIC points, so they are essentially equivalent and all close to a random walk.
- **ADF / KPSS** (§9) decided d: the raw Close fails both tests (ADF p = 1.0, KPSS p = 0.01), so it is not stationary. The first difference passes ADF (p ≈ 0), so **d = 1**.
- **AIC** = 2k − 2·ln(L): it rewards fit (likelihood L) and penalizes the number of parameters k. Lower is better. It guards against adding p and q terms that do not pay for themselves.
- **One-step-ahead rolling forecast:** in TEST the fitted parameters stay fixed. Each day the model forecasts tomorrow from all actual prices up to today, then "sees" the real value and moves on. This is exactly the ANN's task, so the comparison is fair.
- **ACF / PACF** of the differenced Close showed only tiny spikes (lag 1 ≈ 0.07 in log returns), which says p and q should be small. AIC confirmed it.

---

## 8. Results and honest interpretation

### KSE-100 (TEST: 563 days, 2024-06-28 → 2026-10-01)
| Model | RMSE | MAE | MAPE % | Dir. Acc. % | CV RMSE (DEV) |
|---|---|---|---|---|---|
| ARIMA(1,1,2) | **2,211.5** | **1,391.0** | **0.99** | **56.7** | **275.8** |
| Base ANN (32-16) | 4,940.4 | 4,146.5 | 2.84 | 45.6 | — |
| Tuned ANN (64-32) | 3,735.9 | 2,953.9 | 2.05 | 46.2 | 317.6 |

**Reference: random walk.** Forecast = today's Close. It is a reference point, not a competing model, so it is not in the table: TEST RMSE **2,178.9**, CV RMSE 278.7 ± 157.8.

- **Why the ANN loses:** the highest Close in DEV is **78,810**, but TEST climbs from 77,084 to **189,167**. A ReLU network is piecewise linear and was only fit on inputs up to about 79k. Above that it **cannot extrapolate correctly**, so its forecasts lag and flatten below the real price. That systematic under-prediction in a rising market also explains why its **directional accuracy is below 50%** (46%): it keeps predicting "down" when the market goes up.
  ARIMA (and the random walk) work on *changes* (d = 1), so they follow the price wherever it goes.
- **In CV the ANN was close** (318 vs 276 for ARIMA). Within DEV the validation prices were mostly inside the training range, which confirms the diagnosis.
- **Diebold-Mariano test:** DM = **−11.65**, p = **2.9 × 10⁻²⁸**. ARIMA's squared errors are **significantly smaller** than the ANN's, so this is not luck.
- **R² ≈ 0.99 for every model is not impressive.** Prices are highly autocorrelated, so even "tomorrow = today" gets R² = 0.996. Always compare against the random-walk reference.
- **Permutation importance:** Close_t matters most (RMSE +24,497 when shuffled), then lag1 (+12,843). The most recent price carries most of the information, as expected for a near-random walk.

### Telco (TEST: 1,409 customers)
| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | CV AUC |
|---|---|---|---|---|---|---|
| Logistic Regression @ 0.5 | 0.743 | 0.511 | 0.778 | 0.617 | 0.849 | **0.8591 ± 0.0146** |
| Base ANN (32-16) @ 0.5 | 0.731 | 0.496 | 0.818 | 0.618 | 0.847 | — |
| Tuned ANN (64-32) @ 0.5 | 0.730 | 0.495 | **0.834** | 0.622 | **0.850** | 0.8589 ± 0.0139 |
| Tuned ANN @ 0.55 (CV threshold) | **0.747** | **0.516** | 0.789 | **0.624** | **0.850** | — |

- **Confusion matrix (tuned ANN, 0.5):** TN 717, FP 318, FN 62, **TP 312**. It catches 312 of 374 churners (83%), at the cost of 318 false alarms.
- **ANN vs Logistic Regression is a tie.** The ROC-AUC difference (0.001) is far smaller than the CV standard deviation (≈ 0.014).
  The churn signal is largely **additive**: short tenure, month-to-month contract, no dependents, fiber internet each add risk. A linear model in log-odds already captures that.
  The ANN's extra capacity finds no strong interactions to exploit. The honest conclusion: use Logistic Regression for deployment (simpler, interpretable, 41 parameters), and treat the ANN as confirmation that no hidden non-linear signal was missed.
- **Threshold:** chosen on **out-of-fold CV predictions of the 80% train**, never on test. The CV F1 peaks at **0.55** (CV precision 0.562, recall 0.757, F1 0.645). Applied once to TEST: precision 0.516, recall 0.789, F1 0.624; confusion matrix TN 758, FP 277, FN 79, TP 295. The choice should follow the business costs (§10).
- **Importance (summed AUC drop):** tenure 0.062, Dependents 0.031, Contract 0.024, then TotalCharges 0.007 and InternetService 0.005. Gender, PhoneService and PaperlessBilling are ≈ 0, which matches their non-significant chi-square in notebook 00 (gender, PhoneService).

---

## 9. Data issues — test, handling and cost

| Issue | How we detected it | What we did | Cost |
|---|---|---|---|
| **Non-stationarity** | ADF p = 1.0 and KPSS p = 0.01 on raw Close | d = 1 in ARIMA; the ANN stays on raw prices (assignment choice), so it suffers out of range | tests take < 1 s |
| **Growing volatility** (heteroskedasticity) | KPSS still rejects point changes (p = 0.01) while log changes pass (p = 0.10); rolling 60-day std rises with the level | noted; log Close would be cleaner | rolling std O(n) |
| **Flat prices (2008 floor)** | runs of identical consecutive Close: 8 runs, 36 repeated rows, Sep–Dec 2008 | **kept**: a real market regime (KSE price floor from 27 Aug 2008), not an error | O(n) |
| **Humps / regime breaks** | smoothed log-price peaks: tops Feb 2008 and Mar 2017, bottoms Mar 2009 and Aug 2019, then a 2023–26 rally | expanding-window CV tests the models across regimes; the TEST regime is far above DEV | O(n) |
| **Outliers / jumps** | daily changes beyond ±4 std: 59 days, all 2024–26 (the level effect) | reported, not removed (real shocks) | O(n) |
| **Bad Sunday row** | weekday check: 2024-01-07 is a Sunday, Close 78,824 (+14.3k then −14.6k) | **dropped** (the exchange is closed on Sundays) | O(n) |
| **Volatility clustering** | rolling 60-day std of daily changes | noted; affects the error size per period (a GARCH model would capture it) | O(n) |
| **Day-first dates** | `02/01/2004` parsed as 1 Feb without `dayfirst=True` | `pd.to_datetime(..., dayfirst=True)` | — |
| **Class imbalance** (Telco) | 26.5% churn | stratified splits, class weights, recall/F1/AUC instead of accuracy | none |
| **Blank TotalCharges** | 11 rows, all tenure 0 | filled with 0 (never billed) | none |
| **Target leakage columns** | Churn Score / Value / Reason, CLTV in the IBM file | excluded; AUC > 0.95 sanity check | none |

---

## 10. How to improve each model, and the cost

| Idea | Expected effect | Cost |
|---|---|---|
| **Predict returns (or log Close) instead of raw price** | removes the extrapolation problem; the ANN learns changes, like ARIMA | minutes; lose the direct "points" interpretation |
| **Walk-forward retraining** (refit every month) | the model keeps seeing the new price range | 20–30 fits instead of 1, roughly 20× the training time |
| **More lags / more features** (volume, high-low range, macro rates) | small gain at best; prices are close to a random walk | cheap to add; higher overfitting risk |
| **LSTM / GRU** | learns longer memory in sequences | 10–50× slower to train; many more parameters; the same extrapolation issue on raw prices |
| **Transformers** | attention over long histories | data-hungry; overkill for 5,000 daily points |
| **ARIMA-ANN hybrid** | ARIMA models the linear part, the ANN models ARIMA's **residuals** (the non-linear leftovers) | two models to tune; gains are usually small |
| **GARCH** for volatility | better uncertainty bands, not better point forecasts | cheap |
| **Threshold tuning** (Telco) | match the business costs: e.g. if a missed churner costs 5× a wasted offer, choose the threshold that minimizes 5·FN + 1·FP | free (one loop over thresholds) |
| **Probability calibration** (Platt / isotonic) | turns scores into trustworthy probabilities for expected-value decisions | cheap; needs a calibration split |
| **SHAP values** | per-customer explanations ("why is *this* customer at risk?") | KernelSHAP is slow (minutes to hours); DeepSHAP is faster |
| **Gradient boosting** (XGBoost / LightGBM) for Telco | often +0.01–0.02 AUC on tabular data | fast; different model family |

---

## 11. 60 likely viva questions with short answers

### Basics (1–20)
1. **What is an artificial neuron?** A weighted sum of inputs plus a bias, passed through an activation: a = f(w·x + b).
2. **What are weights and biases?** Learned parameters. Weights scale each input; the bias shifts the activation threshold.
3. **Why do we need activation functions?** Without them, stacked layers collapse into one linear function, so the network could not learn non-linear patterns.
4. **Why ReLU in the hidden layers?** It is cheap, does not saturate for positive inputs (gradient 1), and so avoids vanishing gradients.
5. **Why a linear output for KSE?** A price can be any real number. ReLU or sigmoid would restrict the range.
6. **Why a sigmoid output for Telco?** It maps to (0, 1), which can be read as the probability of churn.
7. **What is a forward pass?** Computing layer by layer from the inputs to the prediction.
8. **What is backpropagation?** The chain rule applied backwards to get the gradient of the loss with respect to every weight.
9. **What is gradient descent?** Updating each weight by −learning rate × gradient, so the loss goes down.
10. **What is Adam?** Gradient descent with momentum and a per-weight adaptive step size.
11. **Epoch vs batch vs iteration?** An epoch is one pass over the data; a batch is the 32 rows behind one update; an iteration is one update.
12. **What is overfitting?** Fitting noise: training loss falls while validation loss rises.
13. **What does dropout do?** It randomly switches off neurons during training, so the network cannot rely on single neurons.
14. **What is early stopping?** Stopping when the validation loss has not improved for 10 epochs, then restoring the best weights.
15. **What loss do you use and why?** MSE for regression (it punishes big errors); binary cross-entropy for classification (it punishes confident wrong probabilities).
16. **What is a hidden layer?** Any layer between input and output. It learns intermediate features.
17. **Parameter or hyperparameter: the learning rate?** A hyperparameter. It is set before training, not learned.
18. **How many parameters does your KSE network have?** 2,497 (384 + 2,080 + 33).
19. **And the Telco network?** 4,737 (2,624 + 2,080 + 33).
20. **Why fix the random seed?** Reproducibility: same initial weights and same shuffles, so the same results every run.

### Technical and statistical (21–45)
21. **Why scale the inputs?** Large, uneven input ranges make gradient steps unbalanced and training unstable.
22. **Why scale the KSE target too?** Raw targets around 40,000 create huge initial errors and gradients. We inverse-transform before the metrics.
23. **Why fit the scaler on training data only?** Otherwise the test set's mean and std leak into training.
24. **Why StandardScaler, not MinMax?** It is robust to range changes. MinMax maps new highs above 1 and is distorted by outliers.
25. **Why one-hot instead of label encoding?** Label encoding invents an order and distances between categories.
26. **What does `drop="if_binary"` do?** It keeps one 0/1 column for Yes/No features, removing the redundant twin.
27. **Why not shuffled K-Fold for KSE?** It trains on the future to predict the past (leakage) and puts near-duplicate neighbouring days into both parts.
28. **Describe your KSE CV.** Expanding window, 10 folds inside the 90% DEV. Each fold's window is split 80% train / 20% validation, and validation always comes after training.
29. **Why StratifiedKFold for Telco?** Every fold keeps 26.5% churners, so the AUCs are comparable and stable.
30. **What is data leakage? Give an example from your project.** Information from the evaluation data reaching training. Examples: Churn Score in the IBM file, or fitting the scaler on all data.
31. **What do p, d, q mean?** AR order (past values), the number of differences, and MA order (past errors).
32. **How did you choose d?** ADF and KPSS: raw Close is not stationary, the first difference passes ADF, so d = 1.
33. **ADF vs KPSS?** ADF's null hypothesis is a unit root (not stationary). KPSS's null is stationary. Using both guards against a test's low power.
34. **Why does KPSS reject the differenced Close?** Daily point changes grow with the index level (heteroskedasticity). Log differences pass both tests.
35. **What is AIC?** 2k − 2 ln L: fit minus a complexity penalty. Lower is better. We picked ARIMA(1,1,2), AIC 73,019.6.
36. **Why choose the ARIMA order on DEV only?** So the test period does not influence model selection.
37. **What is a one-step-ahead rolling forecast?** Each day, forecast tomorrow using all real data up to today, with the parameters fixed.
38. **What does the Diebold-Mariano test tell you?** Whether two forecasts' losses differ significantly. DM = −11.65 (p ≈ 3e-28): ARIMA is significantly better.
39. **Why is R² ≈ 0.99 not impressive?** Prices are highly autocorrelated; even the random walk ("tomorrow = today") gets R² = 0.996.
40. **What is directional accuracy, and why is the ANN's 46%?** The share of correct up/down calls. The ANN under-predicts in a rising market, so it often calls "down".
41. **What is ROC-AUC?** The probability that a random churner gets a higher score than a random stayer. It does not depend on the threshold.
42. **Why not accuracy for Telco?** 73.5% of customers stay, so "always stay" scores 73.5% while catching nobody.
43. **What do class weights do mathematically?** They multiply each sample's loss: churn errors × 1.89, stay errors × 0.68 (n / (2·n_class)).
44. **Why not SMOTE?** Synthetic rows, extra cost, leakage risk if applied outside the folds. Class weights reach the same goal without fake data.
45. **What is permutation importance, and what is its weakness?** Shuffle a feature and measure the performance drop. Weakness: correlated features share credit (tenure and TotalCharges, r = 0.83), so each can look less important than it is.

### Interpretation and "what if" (46–60)
46. **Why does the ANN lose to ARIMA (and even to the random-walk reference) on KSE?** TEST prices (up to 189k) are far above the DEV maximum (78.8k). ReLU networks cannot extrapolate; ARIMA works on changes, so it can.
47. **Why did the ANN do fine in CV?** The validation windows inside DEV stayed mostly within the training range.
48. **What if we predicted returns instead of prices?** The extrapolation problem disappears, but returns are close to unpredictable, so expect accuracy near the random-walk level.
49. **What if we used 20 lags?** More parameters and noise, with little gain: the ACF/PACF show almost no structure beyond lag 1.
50. **What if we used an LSTM?** It would be slower, have more parameters, and face the same extrapolation issue on raw prices. It is only worthwhile with returns and richer features.
51. **What if we had dropped the 2008 flat runs?** We would erase a real regime and create an artificial jump. The impact on the 2024–26 test would be negligible.
52. **What if we had kept the Sunday row?** One fake +14k / −14k spike: it distorts the training errors, the jump statistics and two CV residuals.
53. **Is the Telco ANN better than Logistic Regression?** No meaningful difference: AUC 0.850 vs 0.849, CV 0.8589 vs 0.8591. Prefer Logistic Regression for simplicity and interpretability.
54. **What if the business wants fewer false alarms?** Raise the threshold. On TEST, moving from 0.5 to the CV-chosen 0.55 raises precision from 0.495 to 0.516 and lowers recall from 0.834 to 0.789 (41 fewer false alarms, 17 more missed churners).
55. **What if a missed churner is very expensive?** Lower the threshold. On the out-of-fold CV curve, 0.3 gives recall 0.916 with precision 0.453.
56. **What drives churn?** Short tenure, month-to-month contracts, no dependents, fiber internet without tech support. Gender and phone service do not matter.
57. **What if Churn Score were left in?** The AUC would jump to near 1 because of leakage. Our 0.95 sanity check would stop the notebook.
58. **How would you deploy the Telco model?** Score customers monthly, contact those above a cost-based threshold, and monitor drift and recalibrate.
59. **How would you deploy the KSE model?** I would not deploy a raw-price ANN. Use ARIMA (or simply the last price) for point forecasts, or retrain walk-forward on returns.
60. **What is the single biggest lesson?** Always compare against a simple baseline and test on a truly unseen period. A complex model is only worth it if it beats the simple one.
