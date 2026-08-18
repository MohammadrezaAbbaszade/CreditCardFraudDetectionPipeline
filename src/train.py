from data_prep import load_and_prepare_data
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import confusion_matrix, classification_report, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold, cross_validate, cross_val_predict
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
    ("Decision Tree", DecisionTreeClassifier(max_depth=5,random_state=42))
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




os.makedirs("../models", exist_ok=True)

with open("../models/model.pkl", "wb") as f:
    pickle.dump(knn, f)

with open("../models/scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

print("Model and scaler saved successfully.")