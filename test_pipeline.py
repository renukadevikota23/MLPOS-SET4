import os
import joblib
import pandas as pd

def test_dataset_exists():
    assert os.path.exists("set4_delivery_status.csv")

def test_preprocessing_and_training():
    from train import model

    assert hasattr(model, "predict")

def test_saved_model_exists():
    assert os.path.exists("models/best_delivery_model.joblib")

def test_model_prediction():
    model = joblib.load("models/best_delivery_model.joblib")

    data = pd.read_csv("set4_delivery_status.csv")
    X = data.drop("delivery_status", axis=1)

    prediction = model.predict(X.iloc[:2])

    assert len(prediction) == 2
    assert set(prediction).issubset({"on_time", "delayed"})
    