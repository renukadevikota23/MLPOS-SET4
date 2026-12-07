import joblib
import pandas as pd

from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="E-Commerce Delivery Prediction API")

model = joblib.load("models/best_delivery_model.joblib")

class DeliveryDetails(BaseModel):
    delivery_distance: float
    number_of_items: int
    warehouse_region: str
    weather_condition: str
    shipping_priority: str
    dispatch_hour: int

@app.get("/")
def home():
    return {"message": "Delivery Status Prediction API is running"}

@app.post("/predict")
def predict_delivery(details: DeliveryDetails):

    input_data = pd.DataFrame([details.model_dump()])

    prediction = model.predict(input_data)[0]

    return {
        "predicted_delivery_status": str(prediction)
    }