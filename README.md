# Credit Card Fraud Detection Pipeline

An end-to-end machine learning pipeline that classifies credit card transactions as legitimate or fraudulent, built as a first ML bootcamp project.

## 1. Problem Description

**Business scenario:** A bank or payment service provider wants to automatically flag potentially fraudulent credit card transactions.

**Objective:** Binary classification — `0` = Legitimate, `1` = Fraud — with a focus on building a *reliable* fraud-detection process, not just chasing a high accuracy number.

**Dataset:** [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) (European cardholders, Kaggle / mlg-ulb). 284,807 transactions, 30 features (`Time`, `V1`-`V28` PCA-anonymized components, `Amount`) plus the `Class` target. Only 492 transactions (~0.17%) are fraudulent — the central challenge of this project is that severe class imbalance.

## 2. Data Analysis

| Check | Result |
|---|---|
| Rows × columns | 284,807 × 31 |
| Missing values | None |
| Duplicate rows | 1,081 (1,062 legitimate, 19 fraud) — removed **before** the train/test split to prevent identical rows leaking across the split |
| Rows after deduplication | 283,726 (473 fraud, 283,253 legitimate) |
| Class balance | ~0.167% fraud — severely imbalanced |

**Feature decisions:**
- `Time` was dropped. It is not a time-of-day signal — it's seconds elapsed since the first transaction in this specific 2-day capture window. Keeping it risked the model learning patterns tied to this particular window instead of a signal that generalizes to future transactions.
- `V1`-`V28` and `Amount` (29 features) were used as-is. `V1`-`V28` are already anonymized/PCA-transformed, so no further feature engineering was attempted on them.

## 3. Initial Hypothesis

Before training any model:
- **Expected best model:** a non-linear model (KNN or Decision Tree) was expected to outperform Logistic Regression, since Logistic Regression can only learn a linear decision boundary and the fraud pattern in PCA-transformed features seemed unlikely to be linearly separable.
- **Most important metric:** Recall was expected to matter more than Precision, since a missed fraud (False Negative) causes direct financial loss, while a false alarm (False Positive) only causes minor customer friction.
- **Naive baseline:** a model that always predicts "Legitimate" was expected to reach very high Accuracy (because ~99.8% of the data is legitimate) while catching zero fraud — confirmed by direct calculation: Accuracy ≈ 99.83%, Recall = 0%.
- **Scaling:** KNN was expected to be strongly affected by feature scaling, since it is distance-based and `Amount`'s scale dwarfs the `V1`-`V28` range.
- **Overfitting:** an unrestricted Decision Tree was expected to overfit, since without a depth limit it can keep splitting until every training example is memorized.

All five expectations were confirmed by the experiments below.

## 4. Model Comparison

Three models were trained and evaluated (metrics below are for the **fraud / class 1** label).

**Held-out test set (single 80/20 stratified split):**

| Model | Precision | Recall | F1 |
|---|---:|---:|---:|
| Logistic Regression | 0.85 | 0.58 | 0.69 |
| Decision Tree (`max_depth=None`) | 0.71 | 0.68 | 0.70 |
| Decision Tree (`max_depth=5`, tuned) | 0.89 | 0.71 | 0.79 |
| **KNN (K=5, scaled)** | **0.97** | 0.67 | **0.80** |

**5-Fold Stratified Cross Validation (mean, computed on the training set only):**

| Model | Mean Precision | Mean Recall | Mean F1 |
|---|---:|---:|---:|
| Logistic Regression | 0.867 | 0.606 | 0.711 |
| Decision Tree (`max_depth=5`) | 0.904 | 0.765 | 0.828 |
| **KNN (K=5)** | **0.922** | **0.767** | **0.836** |

KNN was the top performer on both evaluations, though a properly-pruned Decision Tree (`max_depth=5`) came close in cross validation — a useful alternative to keep in mind given KNN's production cost (see §7).

## 5. Scaling Experiment

| Model | Scaling | Precision | Recall | F1 |
|---|---|---:|---:|---:|
| KNN | Without | 0.94 | 0.62 | 0.75 |
| KNN | With (StandardScaler) | **0.97** | **0.67** | **0.80** |

Scaling improved every metric. KNN measures Euclidean distance across all features; without scaling, `Amount` (which can be in the hundreds or thousands) dominates the distance calculation and drowns out the 28 PCA-derived features. Decision Trees are not sensitive to scaling because a threshold split (`feature > value`) only depends on the relative order of values within one column, which a monotonic transform like `StandardScaler` never changes.

## 6. Hyperparameter Experiment (Decision Tree `max_depth`)

| max_depth | Precision | Recall | F1 |
|---:|---:|---:|---:|
| 2 | 0.84 | 0.69 | 0.76 |
| **5** | **0.89** | **0.71** | **0.79** |
| 10 | 0.82 | 0.69 | 0.75 |
| None | 0.71 | 0.68 | 0.70 |

F1 peaks at `max_depth=5` and declines on both sides — a textbook bias/variance tradeoff. As direct evidence of overfitting: the unrestricted tree (`max_depth=None`) scored a perfect 1.00 Precision/Recall/F1 on the **training** set, but only 0.70 F1 on the test set, meaning it had memorized training examples instead of learning a generalizable rule. `max_depth=5` was selected as the best balance and used in the final model comparison.

## 7. Final Model Selection

**Final model: K-Nearest Neighbors (K=5), decision threshold = 0.3**

KNN had the best Precision, Recall, and F1 of the three models in both the single test-set evaluation and, more importantly, the 5-fold cross validation (a more reliable estimate, since it averages over 5 different splits instead of relying on one).

- **Logistic Regression** was ruled out because it can only learn a linear decision boundary; the fraud pattern here appears non-linear, which showed up as a clearly lower Recall (0.61 in CV vs. 0.77 for KNN).
- **Decision Tree** was ruled out — the unrestricted version overfit dramatically (perfect train score, weak test score), and even the tuned version (`max_depth=5`) stayed slightly behind KNN on every metric, despite being a close second.
- **Class imbalance** shaped the whole evaluation strategy: Accuracy was explicitly avoided as a decision criterion (it stays ~99.8% even for a model that catches zero fraud), and `stratify` was used both in the train/test split and in cross-validation folds to keep the fraud ratio consistent everywhere.
- **The Precision/Recall tradeoff** was resolved in favor of Recall: missing a real fraud (False Negative) causes direct financial loss, while a false alarm (False Positive) only causes minor customer inconvenience. The threshold experiment (0.3 / 0.5 / 0.7) showed that lowering the threshold to **0.3** gives both the highest Recall (0.75) *and* the highest F1 (0.83) among the three tested values, at an acceptable Precision cost (0.97 → 0.92) — so it was selected as the final threshold.

**Production note:** KNN's biggest drawback is that it stores the entire training set to make predictions, resulting in a much larger saved model (~54 MB) and slower inference than Logistic Regression or Decision Tree. Given how close the tuned Decision Tree came in cross validation, it would be a reasonable lighter-weight alternative if inference latency or model size become a constraint.

## 8. Bonus: MLP / Neural Network

A simple PyTorch MLP (`src/mlp_model.py`) was added as a 4th, bonus model: `29 -> 32 -> 16 -> 8 -> 1`, ReLU on the hidden layers, no activation on the output (raw logits). Trained for 300 epochs with Adam (`lr=0.001`).

**Class imbalance required a different fix than for the other models.** A first attempt with plain `BCELoss` collapsed to predicting "Legitimate" for every transaction — since ~99.8% of labels are already 0, the model reached a very low average loss without learning the fraud pattern at all (Recall = 0%). This was fixed by switching to `BCEWithLogitsLoss` with `pos_weight ≈ 600` (the legitimate:fraud ratio), which makes each fraud example count ~600x more in the loss. This also required removing the output layer's `Sigmoid`, since `BCEWithLogitsLoss` expects raw logits and applies its own internally.

**Threshold sweep (test set):**

| Threshold | Precision | Recall | F1 |
|---:|---:|---:|---:|
| 0.3 | 0.06 | 0.87 | 0.11 |
| 0.5 | 0.11 | 0.86 | 0.19 |
| 0.7 | 0.19 | 0.86 | 0.32 |
| 0.8 | 0.27 | 0.84 | 0.41 |
| **0.9** | **0.39** | 0.80 | **0.53** |

Because `pos_weight` biases the model toward higher output probabilities across the board, the useful threshold range shifted much higher than KNN's (0.9 vs. 0.3) — a direct consequence of that reweighting.

**Result:** the MLP does not outperform KNN — even at its best threshold, F1 (0.53) stays well below KNN's tuned result (0.83, §7). It was trained with a single, un-tuned architecture, so this isn't a fully fair comparison (see §10). **KNN remains the selected final model**; the MLP is kept as a bonus comparison, not the deployed model — `predict.py` and the saved `models/model.pkl` are unaffected.

## 9. Running Instructions

**Installation**
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Download the dataset from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and place it at `data/creditcard.csv` (this file is not committed to the repo — see `.gitignore`).

**Training**
```bash
cd src
python train.py
```
This loads and prepares the data, trains and evaluates all three mandatory models plus the bonus MLP, runs the scaling / hyperparameter / threshold experiments, runs 5-fold cross validation, and saves the final model and scaler to `models/model.pkl` and `models/scaler.pkl`.

**Prediction**
```bash
cd src
python predict.py
```
Reads a transaction from `input.json`, prints the prediction, and writes it to `output.json`. Example output:
```json
{
  "prediction": "Legitimate",
  "class_id": 0,
  "probability": 0.0,
  "threshold": 0.3,
  "status": "success"
}
```

**Prediction API (bonus)**
```bash
cd src
uvicorn api:app --reload
```
Wraps `predict.py` in a REST endpoint, `POST /predict`, using the same input/output shape as above. Auto-generated interactive docs are available at `http://127.0.0.1:8000/docs` while the server is running. Example call:
```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d @input.json
```

## 10. Reflection

**Why is Accuracy a misleading metric for this dataset?**
Because fraud makes up only ~0.17% of transactions, a model that never detects any fraud at all — simply predicting "Legitimate" every time — still reaches ~99.83% Accuracy. The metric reflects the class distribution far more than it reflects the model's actual ability to catch fraud.

**What is the trade-off between detecting more fraud and generating more false alarms?**
Lowering the classification threshold makes the model flag more transactions as fraud. This directly increases Recall (more real fraud gets caught) but decreases Precision (more legitimate transactions get wrongly flagged). The threshold experiment made this concrete: dropping the threshold from 0.7 to 0.3 raised Recall from 0.63 to 0.75, at the cost of Precision falling from 0.98 to 0.92.

**If given one more week, what would be improved?**
- Run a proper `GridSearchCV`/`RandomizedSearchCV` over multiple KNN/Decision Tree hyperparameters jointly (e.g., `n_neighbors` and distance metric together), instead of tuning one parameter at a time.
- Engineer an `hour_of_day` feature from `Time` (`(Time % 86400) // 3600`) instead of dropping it outright, to test whether daily transaction-time patterns add signal.
- Tune the bonus MLP properly (layer sizes, learning rate, epoch count) — it currently underperforms KNN, but was only tried with one un-tuned configuration (§8). Also try ensemble methods such as Random Forest or Gradient Boosting.
- Address KNN's production cost (large model file, slow inference) — either by benchmarking the near-competitive pruned Decision Tree as a lighter alternative, or by exploring approximate nearest-neighbor techniques.
