# pip install fastapi uvicorn pydantic

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pandas as pd
import numpy as np
import torch
from chronos import ChronosPipeline

# --- 1. Pydantic Models for API Validation ---
class StockDataPoint(BaseModel):
    date: str
    ind: float
    tri: float
    nconst: int

# --- 2. Initialize App and Globals ---
app = FastAPI(title="Stock Anomaly Detection API")

# Load model globally so it only loads once on startup
print("Loading Chronos model...")
pipeline = ChronosPipeline.from_pretrained(
    "amazon/chronos-t5-small",
    device_map="cuda" if torch.cuda.is_available() else "cpu",
    torch_dtype=torch.bfloat16,
)

# Mocking historical data in memory. 
# IN PRODUCTION: Fetch this from TimescaleDB, InfluxDB, or Snowflake instead.
dates = pd.date_range(start="2014-01-01", periods=2500, freq="B")
historical_df = pd.DataFrame({
    "date": dates,
    "ind": np.linspace(1000, 5000, 2500) + np.random.normal(0, 50, 2500),
    "tri": np.linspace(1200, 6000, 2500) + np.random.normal(0, 60, 2500),
    "nconst": np.random.randint(45, 55, 2500)
})


# --- 3. Core Logic ---
def check_for_anomalies(history: pd.DataFrame, new_data: dict, cols: list, context_length: int = 512):
    results = {"date": new_data['date'], "anomalies": {}}
    
    for col in cols:
        context_data = history[col].tail(context_length).values
        context_tensor = torch.tensor(context_data, dtype=torch.float32).unsqueeze(0)
        
        forecast = pipeline.predict(
            context=context_tensor,
            prediction_length=1,
            num_samples=100, 
        )
        
        samples = forecast[0, :, 0].numpy() 
        lower_bound = np.percentile(samples, 1)
        upper_bound = np.percentile(samples, 99)
        
        actual_val = new_data[col]
        is_anomaly = actual_val < lower_bound or actual_val > upper_bound
        
        results["anomalies"][col] = {
            "value": actual_val,
            "expected_range": [float(round(lower_bound, 2)), float(round(upper_bound, 2))],
            "is_anomaly": bool(is_anomaly)
        }
    return results


# --- 4. API Endpoints ---
@app.post("/detect")
async def detect_stock_anomaly(payload: StockDataPoint):
    global historical_df
    
    try:
        new_data_dict = payload.model_dump()
        
        # Run detection
        report = check_for_anomalies(
            history=historical_df, 
            new_data=new_data_dict, 
            cols=['ind', 'tri', 'nconst']
        )
        
        # Append the new data to our rolling historical dataframe 
        # so the next prediction has the most updated context
        new_row_df = pd.DataFrame([new_data_dict])
        new_row_df['date'] = pd.to_datetime(new_row_df['date'])
        historical_df = pd.concat([historical_df, new_row_df], ignore_index=True)
        
        return {
            "status": "success",
            "message": "Data processed",
            "report": report
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health_check():
    return {"status": "active", "historical_records_loaded": len(historical_df)}

# To run the server
# uvicorn app:app --reload --port 8000

# curl -X 'POST' \
#   'http://127.0.0.1:8000/detect' \
#   -H 'accept: application/json' \
#   -H 'Content-Type: application/json' \
#   -d '{
#   "date": "2026-03-18",
#   "ind": 5050.5,
#   "tri": 9500.0,
#   "nconst": 50
# }'


# {
#   "status": "success",
#   "message": "Data processed",
#   "report": {
#     "date": "2026-03-18",
#     "anomalies": {
#       "ind": {
#         "value": 5050.5,
#         "expected_range": [4920.12, 5105.88],
#         "is_anomaly": false
#       },
#       "tri": {
#         "value": 9500.0,
#         "expected_range": [5950.45, 6120.30],
#         "is_anomaly": true
#       },
#       "nconst": {
#         "value": 50,
#         "expected_range": [45.0, 55.0],
#         "is_anomaly": false
#       }
#     }
#   }
# }