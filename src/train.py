from data_prep import load_and_prepare_data
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix, classification_report, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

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
