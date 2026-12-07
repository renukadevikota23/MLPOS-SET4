import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

df = pd.read_csv("set4_delivery_status.csv").drop_duplicates()

X = df.drop("delivery_status", axis=1)
y = df["delivery_status"].astype(str).str.strip().str.lower()

num_cols = X.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

cat_cols = X.select_dtypes(
    include=["object", "category", "bool"]
).columns.tolist()

preprocessor = ColumnTransformer([
    ("num", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]), num_cols),

    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]), cat_cols)
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=100, random_state=42
    ))
])

model.fit(X_train, y_train)

predictions = model.predict(X_test)
score = f1_score(
    y_test, predictions, average="weighted", zero_division=0
)

print("Weighted F1 Score:", score)

os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/best_delivery_model.joblib")

# Fail the CI workflow if performance is below the chosen threshold.
if score < 0.50:
    raise ValueError("Model performance is below the required threshold.")