import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_and_prepare_data(path="../data/creditcard.csv"):
    # ------------------------------------------------------------------
    # 1) Load raw data
    # ------------------------------------------------------------------
    df = pd.read_csv(path)

    # ------------------------------------------------------------------
    # 2) Duplicate check + removal (must happen BEFORE the split,
    #    otherwise an identical row could land in both train and test
    #    and leak information between them)
    # ------------------------------------------------------------------
    print("=" * 60)
    print("STEP 1: Duplicate rows")
    print("=" * 60)
    print(f"Total duplicate rows: {df.duplicated().sum()}")
    print("Duplicate rows broken down by class:")
    print(df[df.duplicated()]["Class"].value_counts())

    df = df.drop_duplicates()
    print(f"Shape after dropping duplicates: {df.shape}")

    # ------------------------------------------------------------------
    # 3) Separate features (X) and target (y)
    #    "Time" is dropped: it's seconds elapsed since the first
    #    transaction in this 2-day capture window, not a real time-of-day
    #    signal, so keeping it risks overfitting to this specific window.
    # ------------------------------------------------------------------
    X = df.drop(columns=["Class", "Time"])
    y = df["Class"]

    # ------------------------------------------------------------------
    # 4) Stratified train/test split
    #    stratify=y keeps the Fraud/Legit ratio equal in both sets,
    #    since Fraud is a rare class (~0.17% of the data).
    # ------------------------------------------------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("=" * 60)
    print("STEP 2: Train/Test split")
    print("=" * 60)
    print(f"X_train shape: {X_train.shape} | X_test shape: {X_test.shape}")
    print("Class distribution in y_train:")
    print(y_train.value_counts())
    print("Class distribution in y_test:")
    print(y_test.value_counts())

    # ------------------------------------------------------------------
    # 5) Feature scaling
    #    Fit ONLY on training data, then transform both sets.
    #    Fitting on test data (or on the full dataset before the split)
    #    would leak test-set statistics into preprocessing.
    # ------------------------------------------------------------------
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train, X_test, X_train_scaled, X_test_scaled, y_train, y_test, scaler
