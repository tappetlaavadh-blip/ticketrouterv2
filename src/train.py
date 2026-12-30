
import os
import mlflow
import mlflow.sklearn
import pandas as pd

from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

ROOT = Path(__file__).resolve().parents[1]

TRAIN_FILE = ROOT / "data/processed/train.csv"
TEST_FILE = ROOT / "data/processed/test.csv"
MODEL_DIR = ROOT / "models"

TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "sqlite:////content/drive/MyDrive/TicketRouter-FDE/mlflow/mlflow.db"
)

mlflow.set_tracking_uri(TRACKING_URI)
mlflow.set_experiment("ticket-router-fde")


def main():

    train_df = pd.read_csv(TRAIN_FILE)
    test_df = pd.read_csv(TEST_FILE)

    X_train = train_df["text"]
    y_train = train_df["queue"]

    X_test = test_df["text"]
    y_test = test_df["queue"]

    vectorizer_max_features = 5000
    regularization = 1.0

    model = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                max_features=vectorizer_max_features,
                ngram_range=(1, 2),
                sublinear_tf=True
            )
        ),
        (
            "classifier",
            LogisticRegression(
                C=regularization,
                max_iter=1000,
                random_state=42
            )
        )
    ])

    with mlflow.start_run(run_name="tfidf-logistic-regression"):

        mlflow.log_param("algorithm", "LogisticRegression")
        mlflow.log_param("vectorizer", "TF-IDF")
        mlflow.log_param("max_features", vectorizer_max_features)
        mlflow.log_param("ngram_range", "1,2")
        mlflow.log_param("regularization_C", regularization)
        mlflow.log_param("training_records", len(train_df))
        mlflow.log_param("testing_records", len(test_df))

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        accuracy = accuracy_score(y_test, predictions)
        precision = precision_score(
            y_test, predictions, average="weighted", zero_division=0
        )
        recall = recall_score(
            y_test, predictions, average="weighted", zero_division=0
        )
        f1 = f1_score(
            y_test, predictions, average="weighted", zero_division=0
        )

        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_metric("precision", precision)
        mlflow.log_metric("recall", recall)
        mlflow.log_metric("f1_score", f1)

        print("\nModel evaluation:")
        print("Accuracy:", accuracy)
        print("Precision:", precision)
        print("Recall:", recall)
        print("F1 Score:", f1)

        print("\nClassification report:")
        print(classification_report(y_test, predictions))

        MODEL_DIR.mkdir(parents=True, exist_ok=True)

        model_path = MODEL_DIR / "ticket_router_model.pkl"

        import joblib
        joblib.dump(model, model_path)

        mlflow.log_artifact(str(model_path), artifact_path="model")

        mlflow.sklearn.log_model(
            sk_model=model,
            name="ticket-router-model"
        )

        print("\nModel saved:", model_path)
        print("MLflow tracking URI:", TRACKING_URI)


if __name__ == "__main__":
    main()
