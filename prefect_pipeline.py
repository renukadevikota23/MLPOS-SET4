from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import mlflow
import pandas as pd
import seaborn as sns
from prefect import flow, task
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


PROJECT_DIR = Path(__file__).resolve().parent
DATASET_PATH = PROJECT_DIR / "data" / "set4_delivery_status.csv"
ARTIFACTS_DIR = PROJECT_DIR / "artifacts"
EXPERIMENT_NAME = "Delivery_Status_Prediction"

NUMERIC_FEATURES = [
    "delivery_distance_km",
    "items_in_order",
    "dispatch_hour",
]

CATEGORICAL_FEATURES = [
    "warehouse_region",
    "weather_condition",
    "shipping_priority",
]


@task(name="load-data-and-run-eda")
def load_data(dataset_path: Path) -> pd.DataFrame:
    df = pd.read_csv(dataset_path)

    print("First Five Records:")
    print(df.head())
    print("\nDataset Shape:", df.shape)
    print("\nData Types:")
    print(df.dtypes)
    print("\nSummary Statistics:")
    print(df.describe(include="all"))
    print("\nMissing Values:")
    print(df.isnull().sum())
    print("\nDuplicate Records:", df.duplicated().sum())

    plt.figure(figsize=(6, 4))
    sns.countplot(data=df, x="delivery_status")
    plt.title("Delivery Status Distribution")
    plt.xlabel("Delivery Status")
    plt.ylabel("Number of Orders")
    plt.show()
    plt.close()

    plt.figure(figsize=(7, 4))
    sns.boxplot(data=df, x="delivery_status", y="delivery_distance_km")
    plt.title("Delivery Distance vs Delivery Status")
    plt.xlabel("Delivery Status")
    plt.ylabel("Delivery Distance (KM)")
    plt.show()
    plt.close()

    return df


@task(name="preprocess-data")
def preprocess_data(df: pd.DataFrame):
    df = df.drop_duplicates().dropna(subset=["delivery_status"])
    X = df.drop("delivery_status", axis=1)
    y = df["delivery_status"].astype(str).str.strip().str.lower()

    numeric_transformer = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocessor = ColumnTransformer(
        [
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    print("\nTraining Data:", X_train.shape)
    print("Testing Data:", X_test.shape)
    print("\nPreprocessing Completed!")

    return X_train, X_test, y_train, y_test, preprocessor


@task(name="train-models")
def train_models(X_train, y_train, preprocessor) -> dict[str, Pipeline]:
    classifiers = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            random_state=42,
        ),
    }

    trained_models = {}
    for name, classifier in classifiers.items():
        model = Pipeline(
            [
                ("preprocessing", clone(preprocessor)),
                ("classifier", classifier),
            ]
        )
        model.fit(X_train, y_train)
        trained_models[name] = model
        print(f"Trained: {name}")

    return trained_models


@task(name="evaluate-models-and-log-to-mlflow")
def evaluate_models(trained_models, X_test, y_test) -> dict[str, dict[str, float]]:
    ARTIFACTS_DIR.mkdir(exist_ok=True)
    mlflow.set_experiment(EXPERIMENT_NAME)

    results = {}
    best_model = None
    best_name = ""
    best_score = -1.0

    for name, model in trained_models.items():
        y_pred = model.predict(X_test)
        metrics = {
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(
                y_test, y_pred, pos_label="delayed", zero_division=0
            ),
            "recall": recall_score(
                y_test, y_pred, pos_label="delayed", zero_division=0
            ),
            "f1_score": f1_score(
                y_test, y_pred, pos_label="delayed", zero_division=0
            ),
        }
        results[name] = metrics

        print(f"\n{'=' * 32}\nMODEL: {name}\n{'=' * 32}")
        for metric, value in metrics.items():
            print(f"{metric.replace('_', ' ').title():10}: {value:.4f}")
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred))

        classifier = model.named_steps["classifier"]
        model_slug = name.lower().replace(" ", "_")
        confusion_matrix_path = ARTIFACTS_DIR / f"confusion_matrix_{model_slug}.png"
        model_artifact_path = ARTIFACTS_DIR / f"model_{model_slug}.joblib"

        cm = confusion_matrix(y_test, y_pred, labels=["on_time", "delayed"])
        plt.figure(figsize=(5, 4))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=["on_time", "delayed"],
            yticklabels=["on_time", "delayed"],
        )
        plt.xlabel("Predicted")
        plt.ylabel("Actual")
        plt.title(f"{name} Confusion Matrix")
        plt.savefig(confusion_matrix_path, bbox_inches="tight")
        plt.show()
        plt.close()

        joblib.dump(model, model_artifact_path)
        with mlflow.start_run(run_name=name):
            mlflow.log_param("model_type", name)
            mlflow.log_param("positive_class", "delayed")
            mlflow.log_params(
                {
                    f"classifier.{key}": str(value)
                    for key, value in classifier.get_params().items()
                }
            )
            mlflow.log_metrics(metrics)
            mlflow.log_artifact(
                str(confusion_matrix_path), artifact_path="confusion_matrices"
            )
            mlflow.log_artifact(str(model_artifact_path), artifact_path="models")

        if metrics["f1_score"] > best_score:
            best_model = model
            best_name = name
            best_score = metrics["f1_score"]

    if best_model is None:
        raise RuntimeError("No models were trained for evaluation.")

    joblib.dump(best_model, ARTIFACTS_DIR / "best_model.joblib")
    print(f"\nBEST MODEL: {best_name}")
    print(f"BEST F1 SCORE: {best_score:.4f}")
    print("Best Model Saved Successfully!")

    return results


@flow(name="e-commerce-delivery-status-pipeline")
def delivery_status_pipeline(
    dataset_path: Path = DATASET_PATH,
) -> dict[str, dict[str, float]]:
    df = load_data(dataset_path)
    X_train, X_test, y_train, y_test, preprocessor = preprocess_data(df)
    trained_models = train_models(X_train, y_train, preprocessor)
    return evaluate_models(trained_models, X_test, y_test)


if __name__ == "__main__":
    delivery_status_pipeline()
