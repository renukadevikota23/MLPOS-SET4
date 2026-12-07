
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import joblib
import mlflow

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


# =====================================
# 1. LOAD DATASET AND EDA
# =====================================

df = pd.read_csv("data/set4_delivery_status.csv")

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


# =====================================
# 2. DATA VISUALIZATION
# =====================================

# Delivery status distribution
plt.figure(figsize=(6, 4))

sns.countplot(data=df, x="delivery_status")

plt.title("Delivery Status Distribution")
plt.xlabel("Delivery Status")
plt.ylabel("Number of Orders")

plt.show()


# Distance vs delivery status
plt.figure(figsize=(7, 4))

sns.boxplot(
    data=df,
    x="delivery_status",
    y="delivery_distance_km"
)

plt.title("Delivery Distance vs Delivery Status")
plt.xlabel("Delivery Status")
plt.ylabel("Delivery Distance (KM)")

plt.show()


# =====================================
# 3. DATA PREPROCESSING
# =====================================

df = df.drop_duplicates()

df = df.dropna(subset=["delivery_status"])

X = df.drop("delivery_status", axis=1)

y = df["delivery_status"].astype(str).str.strip().str.lower()

# Identify features
numeric_features = [
    "delivery_distance_km",
    "items_in_order",
    "dispatch_hour"
]

categorical_features = [
    "warehouse_region",
    "weather_condition",
    "shipping_priority"
]

# Numerical preprocessing
numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Categorical preprocessing
categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# Combine preprocessing
preprocessor = ColumnTransformer([
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Data:", X_train.shape)
print("Testing Data:", X_test.shape)

print("\nPreprocessing Completed!")


# =====================================
# 4. MODEL TRAINING AND EVALUATION
# =====================================

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )
}

best_model = None
best_score = -1
best_name = ""

os.makedirs("artifacts", exist_ok=True)
mlflow.set_experiment("Delivery_Status_Prediction")

for name, classifier in models.items():

    print("\n================================")
    print("MODEL:", name)
    print("================================")

    model = Pipeline([
        ("preprocessing", preprocessor),
        ("classifier", classifier)
    ])

    with mlflow.start_run(run_name=name):
        mlflow.log_param("model_type", name)
        mlflow.log_param("positive_class", "delayed")
        mlflow.log_params({
            f"classifier.{key}": str(value)
            for key, value in classifier.get_params().items()
        })

        # Train
        model.fit(X_train, y_train)

        # Predict
        y_pred = model.predict(X_test)

        # Metrics
        accuracy = accuracy_score(y_test, y_pred)

        precision = precision_score(
            y_test, y_pred,
            pos_label="delayed",
            zero_division=0
        )

        recall = recall_score(
            y_test, y_pred,
            pos_label="delayed",
            zero_division=0
        )

        f1 = f1_score(
            y_test, y_pred,
            pos_label="delayed",
            zero_division=0
        )

        mlflow.log_metrics({
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1_score": f1
        })

        print("Accuracy :", round(accuracy, 4))
        print("Precision:", round(precision, 4))
        print("Recall   :", round(recall, 4))
        print("F1 Score :", round(f1, 4))

        print("\nClassification Report:")
        print(classification_report(y_test, y_pred))

        # Confusion Matrix
        cm = confusion_matrix(
            y_test,
            y_pred,
            labels=["on_time", "delayed"]
        )

        plt.figure(figsize=(5, 4))

        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=["on_time", "delayed"],
            yticklabels=["on_time", "delayed"]
        )

        plt.xlabel("Predicted")
        plt.ylabel("Actual")
        plt.title(name + " Confusion Matrix")

        confusion_matrix_path = os.path.join(
            "artifacts",
            f"confusion_matrix_{name.lower().replace(' ', '_')}.png"
        )
        plt.savefig(confusion_matrix_path, bbox_inches="tight")
        mlflow.log_artifact(confusion_matrix_path, artifact_path="confusion_matrices")
        plt.show()
        plt.close()

        model_artifact_path = os.path.join(
            "artifacts",
            f"model_{name.lower().replace(' ', '_')}.joblib"
        )
        joblib.dump(model, model_artifact_path)
        mlflow.log_artifact(model_artifact_path, artifact_path="models")

        # Select best model using F1 score
        if f1 > best_score:
            best_score = f1
            best_model = model
            best_name = name


# =====================================
# 5. BEST MODEL SELECTION
# =====================================

print("\n================================")
print("BEST MODEL:", best_name)
print("BEST F1 SCORE:", round(best_score, 4))
print("================================")


# =====================================
# 6. SAVE BEST MODEL
# =====================================

joblib.dump(
    best_model,
    "artifacts/best_model.joblib"
)

print("\nBest Model Saved Successfully!")
