from data_prep import load_and_prepare_data
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import confusion_matrix, classification_report, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold, cross_validate, cross_val_predict
from mlp_model import FraudMLP
import torch
import torch.nn as nn
import pickle
import os

X_train, X_test, X_train_scaled, X_test_scaled, y_train, y_test, scaler = load_and_prepare_data()


def show_confusion_matrix(y_true, y_pred, title, labels=("Legitimate", "Fraud")):
    """Plot a confusion matrix with the given title."""
    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, cmap="Blues", display_labels=list(labels)
    )
    plt.title(title)
    plt.show()


# ======================================================================
# MODEL 1: Logistic Regression (linear baseline)
# ======================================================================
print("\n" + "=" * 60)
print("MODEL 1: Logistic Regression")
print("=" * 60)

log_reg = LogisticRegression(random_state=42)
log_reg.fit(X_train_scaled, y_train)
log_reg_predictions = log_reg.predict(X_test_scaled)

show_confusion_matrix(y_test, log_reg_predictions, "Logistic Regression - Confusion Matrix")
print(confusion_matrix(y_test, log_reg_predictions))
print(classification_report(y_test, log_reg_predictions))


# ======================================================================
# MODEL 2: KNN (with scaling)
# ======================================================================
print("\n" + "=" * 60)
print("MODEL 2: KNN (with scaling)")
print("=" * 60)

knn = KNeighborsClassifier()
knn.fit(X_train_scaled, y_train)
knn_predictions = knn.predict(X_test_scaled)

show_confusion_matrix(y_test, knn_predictions, "KNN (Scaled) - Confusion Matrix")
print(confusion_matrix(y_test, knn_predictions))
print(classification_report(y_test, knn_predictions))


# ----------------------------------------------------------------------
# Mandatory Experiment 1 (project section 10): effect of scaling on KNN.
# Same model, same data, only difference is scaling -> isolates its effect.
# ----------------------------------------------------------------------
print("\n" + "-" * 60)
print("EXPERIMENT 1: KNN without scaling")
print("-" * 60)

knn_no_scaling = KNeighborsClassifier()
knn_no_scaling.fit(X_train, y_train)
knn_no_scaling_predictions = knn_no_scaling.predict(X_test)

show_confusion_matrix(y_test, knn_no_scaling_predictions, "KNN (No Scaling) - Confusion Matrix")
print(confusion_matrix(y_test, knn_no_scaling_predictions))
print(classification_report(y_test, knn_no_scaling_predictions))


# ======================================================================
# MODEL 3: Decision Tree, unrestricted depth
# Trained + evaluated on BOTH train and test to expose overfitting:
# a tree with no depth limit can memorize the training set.
# ======================================================================
print("\n" + "=" * 60)
print("MODEL 3: Decision Tree (max_depth=None)")
print("=" * 60)

tree_model = DecisionTreeClassifier(random_state=42)
tree_model.fit(X_train_scaled, y_train)
tree_train_predictions = tree_model.predict(X_train_scaled)
tree_test_predictions = tree_model.predict(X_test_scaled)

show_confusion_matrix(y_train, tree_train_predictions, "Decision Tree - Train Confusion Matrix")
show_confusion_matrix(y_test, tree_test_predictions, "Decision Tree - Test Confusion Matrix")

print("Train Report (used to check for overfitting):")
print(classification_report(y_train, tree_train_predictions))
print("Test Report:")
print(classification_report(y_test, tree_test_predictions))


# ----------------------------------------------------------------------
# Mandatory Experiment 2 (project section 11): hyperparameter analysis.
# Compares max_depth values to find the bias/variance sweet spot.
# ----------------------------------------------------------------------
print("\n" + "-" * 60)
print("EXPERIMENT 2: Decision Tree max_depth comparison")
print("-" * 60)

for depth in [2, 5, 10, None]:
    depth_model = DecisionTreeClassifier(max_depth=depth, random_state=42)
    depth_model.fit(X_train_scaled, y_train)
    depth_predictions = depth_model.predict(X_test_scaled)

    print(f"max_depth = {depth}")
    print(classification_report(y_test, depth_predictions))
    print("-" * 40)


# ======================================================================
# 5-FOLD STRATIFIED CROSS VALIDATION (project section 9)
# Run on X_train_scaled / y_train only - X_test stays untouched for the
# final evaluation.
# ======================================================================
print("\n" + "=" * 60)
print("CROSS VALIDATION: 5-Fold Stratified (all models)")
print("=" * 60)

models = [
    ("Logistic Regression", LogisticRegression(random_state=42)),
    ("KNN", KNeighborsClassifier()),
    ("Decision Tree", DecisionTreeClassifier(max_depth=5, random_state=42))
]

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for name, model in models:
    cv_results = cross_validate(
        model,
        X_train_scaled,
        y_train,
        cv=skf,
        scoring=["precision", "recall", "f1"]
    )
    print(f"{name}:")
    print("  Mean Precision:", cv_results["test_precision"].mean())
    print("  Mean Recall:", cv_results["test_recall"].mean())
    print("  Mean F1:", cv_results["test_f1"].mean())
    cv_predictions = cross_val_predict(model, X_train_scaled, y_train, cv=skf)
    show_confusion_matrix(y_train, cv_predictions, f"{name} - CV Confusion Matrix")
    print(classification_report(y_train, cv_predictions))
    print("-" * 40)


knn_probabilities = knn.predict_proba(X_test_scaled)[:, 1]

for threshold in [0.3, 0.5, 0.7]:
    threshold_predictions = (knn_probabilities > threshold).astype(int)
    show_confusion_matrix(y_test, threshold_predictions, f"KNN - Threshold={threshold}")
    print(f"Threshold = {threshold}")
    print(classification_report(y_test, threshold_predictions))
    print("-" * 40)


# ======================================================================
# MODEL 4 (Bonus): MLP / Neural Network
# ======================================================================
print("\n" + "=" * 60)
print("MODEL 4 (Bonus): MLP")
print("=" * 60)

# PyTorch works with Tensors, not numpy/pandas -> convert the already-scaled
# train/test splits. y is reshaped to [N, 1] to match the model's output shape.
X_train_tensor = torch.tensor(X_train_scaled, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train.values, dtype=torch.float32).reshape(-1, 1)
X_test_tensor = torch.tensor(X_test_scaled, dtype=torch.float32)

mlp = FraudMLP(input_dim=X_train_tensor.shape[1])

# Class imbalance (~600:1 legitimate:fraud) makes plain BCELoss collapse to
# "always predict legitimate" - it's already right 99.8% of the time, so there's
# little gradient pressure to learn the fraud pattern. pos_weight tells the loss
# to treat each fraud example as ~600 examples, counteracting that collapse.
# BCEWithLogitsLoss (not BCELoss) is used because it expects raw logits, which
# is why FraudMLP's final layer has no Sigmoid - applying it twice would be wrong.
pos_weight = torch.tensor([(y_train == 0).sum() / (y_train == 1).sum()])
loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
optimizer = torch.optim.Adam(mlp.parameters(), lr=0.001)

# Standard PyTorch training loop: forward -> compute loss -> clear old
# gradients -> backpropagate -> update weights.
for epoch in range(300):
    predictions = mlp(X_train_tensor)
    loss = loss_fn(predictions, y_train_tensor)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if epoch % 10 == 0:
        print(f"Epoch {epoch}, Loss: {loss.item()}")


# mlp.eval() + torch.no_grad(): inference mode, no gradient tracking needed.
# Model outputs raw logits, so Sigmoid is applied manually to get probabilities.
mlp.eval()
with torch.no_grad():
    mlp_logits = mlp(X_test_tensor)
    mlp_probabilities = torch.sigmoid(mlp_logits).numpy().flatten()


# ----------------------------------------------------------------------
# Threshold experiment (same idea as the mandatory KNN one): pos_weight
# pushes probabilities up for everyone, so the default 0.5 cutoff is not
# the best one here - sweep thresholds to find the precision/recall balance.
# ----------------------------------------------------------------------
for threshold in [0.3, 0.5, 0.7, 0.8, 0.9]:
    mlp_predictions = (mlp_probabilities > threshold).astype(int)
    show_confusion_matrix(y_test, mlp_predictions, f"MLP - Threshold={threshold}")
    print(f"Threshold = {threshold}")
    print(classification_report(y_test, mlp_predictions))
    print("-" * 40)


# ======================================================================
# Save final model (KNN, threshold=0.3 - see reports/experiments.md)
# ======================================================================
os.makedirs("../models", exist_ok=True)

with open("../models/model.pkl", "wb") as f:
    pickle.dump(knn, f)

with open("../models/scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

print("Model and scaler saved successfully.")