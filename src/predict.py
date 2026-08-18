import json
import pickle

with open("../models/model.pkl", "rb") as f:
    model = pickle.load(f)

with open("../models/scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

FEATURE_COLUMNS = [f"V{i}" for i in range(1, 29)] + ["Amount"]
THRESHOLD = 0.3


def predict(transaction: dict) -> dict:
    features = [transaction[col] for col in FEATURE_COLUMNS]
    features_scaled = scaler.transform([features])
    probability = model.predict_proba(features_scaled)[0][1]
    prediction = 1 if probability > THRESHOLD else 0

    return {
        "prediction": "Fraud" if prediction == 1 else "Legitimate",
        "class_id": prediction,
        "probability": round(float(probability), 4),
        "threshold": THRESHOLD,
        "status": "success"
    }


if __name__ == "__main__":
    with open("input.json") as f:
        input_data = json.load(f)

    result = predict(input_data)
    print(result)

    with open("output.json", "w") as f:
        json.dump(result, f, indent=2)
