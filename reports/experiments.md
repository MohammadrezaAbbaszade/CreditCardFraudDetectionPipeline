# Experiment Log

All experiments use the stratified 80/20 train/test split (`random_state=42`) produced by `src/data_prep.py`, after removing 1,081 duplicate rows (1,062 legitimate, 19 fraud) found before splitting.

## Experiment 1: Effect of Feature Scaling (KNN)

| Model | Scaling | Precision | Recall | F1 |
|---|---|---:|---:|---:|
| KNN (K=5) | Without | 0.94 | 0.62 | 0.75 |
| KNN (K=5) | With (StandardScaler) | **0.97** | **0.67** | **0.80** |

**Why KNN is sensitive to scaling:** KNN classifies by Euclidean distance. `Amount` has a much larger numeric range than the PCA-derived `V1`-`V28` columns, so without scaling it dominates the distance calculation and the other 28 features become almost irrelevant.

**Why Decision Trees are not:** a tree splits on one feature at a time using a threshold (`feature > value`). `StandardScaler` is a monotonic transform, so it never changes which side of a threshold a sample falls on — the tree's structure is identical with or without scaling.

## Experiment 2: Hyperparameter Analysis (Decision Tree `max_depth`)

| max_depth | Precision | Recall | F1 |
|---:|---:|---:|---:|
| 2 | 0.84 | 0.69 | 0.76 |
| **5** | **0.89** | **0.71** | **0.79** |
| 10 | 0.82 | 0.69 | 0.75 |
| None | 0.71 | 0.68 | 0.70 |

For reference, the unrestricted tree (`max_depth=None`) scored a perfect 1.00/1.00/1.00 on the **training** set but only 0.70 F1 on test — a clear overfitting signature. F1 peaks at `max_depth=5` and declines on both sides, a textbook bias-variance tradeoff: too shallow underfits, too deep memorizes training noise. `max_depth=5` was selected as the tuned configuration for the model comparison table below.

## Experiment 3: Classification Threshold (KNN)

| Threshold | Precision | Recall | F1 |
|---:|---:|---:|---:|
| 0.3 | 0.92 | **0.75** | **0.83** |
| 0.5 (default) | 0.97 | 0.67 | 0.80 |
| 0.7 | **0.98** | 0.63 | 0.77 |

Lowering the threshold makes the model flag more transactions as fraud: Recall rises (0.63 → 0.75) while Precision falls (0.98 → 0.92). Because missing real fraud (False Negative) is more costly to the business than a false alarm (False Positive), and because `threshold=0.3` gives both the highest Recall and the highest F1 among the three tested values, it was selected as the final decision threshold.

## Experiment 4 (Bonus): MLP / Neural Network

A simple PyTorch MLP (`src/mlp_model.py`) was trained as a 4th, bonus model: `29 -> 32 -> 16 -> 8 -> 1`, ReLU on the hidden layers, no activation on the output (raw logits). Trained for 300 epochs with Adam (`lr=0.001`).

**Class imbalance broke the naive approach.** A first attempt with plain `BCELoss` collapsed to predicting "Legitimate" for every transaction: since ~99.8% of labels are already 0, the model reached a very low average loss (0.05 after 100 epochs) without learning the fraud pattern at all (Precision/Recall/F1 = 0.00 for the fraud class, at every threshold tested). Fixed by switching to `BCEWithLogitsLoss` with `pos_weight ≈ 600` (the legitimate:fraud ratio in the training set), which makes each fraud example count ~600x more toward the loss. This required removing the output layer's `Sigmoid`, since `BCEWithLogitsLoss` expects raw logits and applies its own internally — pairing it with an already-sigmoided output would apply the function twice.

**Threshold sweep (test set):**

| Threshold | Precision | Recall | F1 |
|---:|---:|---:|---:|
| 0.3 | 0.06 | 0.87 | 0.11 |
| 0.5 | 0.11 | 0.86 | 0.19 |
| 0.7 | 0.19 | 0.86 | 0.32 |
| 0.8 | 0.27 | 0.84 | 0.41 |
| **0.9** | **0.39** | 0.80 | **0.53** |

Because `pos_weight` biases the model toward higher output probabilities across the board, the useful threshold range shifted much higher than KNN's (0.9 vs. 0.3) — a direct consequence of the reweighting, not a coincidence.

**Result: the MLP does not outperform KNN.** Even at its best threshold (0.9), F1 (0.53) stays well below KNN's tuned result (0.83). The MLP used a single, un-tuned architecture and a fixed epoch count — a fair comparison would need its own hyperparameter search (layer sizes, learning rate, epochs), which is listed as a future improvement in the README. KNN remains the selected final model; the MLP is kept as a bonus comparison, not the deployed model.
