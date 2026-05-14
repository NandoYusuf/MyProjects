import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score, confusion_matrix


def make_synthetic_dataset(n_samples=1000, random_state=42):
    rng = np.random.RandomState(random_state)

    # Numeric features
    temperature = rng.normal(loc=25, scale=5, size=n_samples)
    humidity = rng.normal(loc=50, scale=10, size=n_samples)
    pressure = rng.normal(loc=1013, scale=8, size=n_samples)

    # Categorical features
    location = rng.choice(["north", "south", "east", "west"], size=n_samples)
    device_state = rng.choice(["ok", "warning", "fault"], size=n_samples)

    # Synthetic target: condition occurs when a simple rule is satisfied
    condition = (
        (temperature > 27) &
        (humidity > 55) &
        (pressure < 1010) |
        (device_state == "fault")
    ).astype(int)

    data = pd.DataFrame({
        "temperature": temperature,
        "humidity": humidity,
        "pressure": pressure,
        "location": location,
        "device_state": device_state,
        "condition": condition,
    })
    return data


def build_pipeline(numeric_features, categorical_features):
    preprocessing = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse=False),
                categorical_features,
            ),
        ]
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessing", preprocessing),
            ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )
    return pipeline


def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_proba),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
    }
    return metrics


def main():
    data = make_synthetic_dataset(n_samples=1500)

    numeric_features = ["temperature", "humidity", "pressure"]
    categorical_features = ["location", "device_state"]

    X = data[numeric_features + categorical_features]
    y = data["condition"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = build_pipeline(numeric_features, categorical_features)
    model.fit(X_train, y_train)

    metrics = evaluate_model(model, X_test, y_test)

    print("Model evaluation")
    print("----------------")
    print(f"Accuracy: {metrics['accuracy']:.3f}")
    print(f"Precision: {metrics['precision']:.3f}")
    print(f"Recall: {metrics['recall']:.3f}")
    print(f"ROC AUC: {metrics['roc_auc']:.3f}")
    print("Confusion matrix:", metrics["confusion_matrix"])

    sample = pd.DataFrame(
        [
            {
                "temperature": 28.5,
                "humidity": 60.0,
                "pressure": 1008.0,
                "location": "north",
                "device_state": "ok",
            }
        ]
    )
    probability = model.predict_proba(sample)[:, 1][0]
    print(f"Sample input probability of condition: {probability:.3f}")


if __name__ == "__main__":
    main()
