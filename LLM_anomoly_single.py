import pandas as pd
import numpy as np
import torch
from chronos import ChronosPipeline

# 1. Load the Time Series LLM (Chronos)
# 'chronos-t5-small' is lightweight for testing. Use 'base' or 'large' for production accuracy.
pipeline = ChronosPipeline.from_pretrained(
    "amazon/chronos-t5-small",
    device_map="cuda" if torch.cuda.is_available() else "cpu",
    dtype=torch.bfloat16,
)

def detect_anomaly(historical_df, new_data_row, columns_to_check, context_length=512):
    """
    Evaluates a new row of data against historical data to flag anomalies.
    """
    results = {"date": new_data_row['date'], "anomalies": {}}
    
    for col in columns_to_check:
        # Extract the historical context (tail end of your 10-year data)
        # Time Series LLMs have context windows, just like text LLMs.
        context_data = historical_df[col].tail(context_length).values
        context_tensor = torch.tensor(context_data, dtype=torch.float32).unsqueeze(0)
        
        # 2. Forecast the next step with prediction intervals
        # We sample 100 possible paths for the next 1 time step
        forecast = pipeline.predict(
            context_tensor,
            prediction_length=1,
            num_samples=100, 
        )
        
        # Extract the 100 samples for the next time step
        samples = forecast[0, :, 0].numpy() 
        
        # Calculate the 1% and 99% confidence bounds
        lower_bound = np.percentile(samples, 1)
        upper_bound = np.percentile(samples, 99)
        
        # 3. Check the incoming value
        actual_value = new_data_row[col]
        is_anomaly = actual_value < lower_bound or actual_value > upper_bound
        
        results["anomalies"][col] = {
            "actual_value": actual_value,
            "expected_range": (round(lower_bound, 2), round(upper_bound, 2)),
            "is_anomaly": bool(is_anomaly)
        }
        
    return results

# --- Example Execution ---

# 1. Mocking your 10 years of historical data
dates = pd.date_range(start="2014-01-01", periods=2500, freq="B")
historical_data = pd.DataFrame({
    "date": dates,
    "ind": np.linspace(1000, 5000, 2500) + np.random.normal(0, 50, 2500), # Index
    "tri": np.linspace(1200, 6000, 2500) + np.random.normal(0, 60, 2500), # Total Return
    "nconst": np.random.randint(45, 55, 2500)                             # Constituents
})

# Load your data
# historical_data = pd.read_csv("your_stock_data.csv", parse_dates=['date']).sort_values('date')

# 2. The new data point arriving today
new_incoming_data = {
    "date": "2026-03-18",
    "ind": 5050.5,   # Normal value
    "tri": 8000.0,   # Massive spike (Anomaly!)
    "nconst": 50     # Normal value
}

# 3. Run the pipeline
anomaly_report = detect_anomaly(
    historical_df=historical_data, 
    new_data_row=new_incoming_data, 
    columns_to_check=['ind', 'tri', 'nconst']
)

# 4. Output the results
print(f"Report for {anomaly_report['date']}:")
for col, metrics in anomaly_report['anomalies'].items():
    status = "🚨 ANOMALY" if metrics['is_anomaly'] else "✅ Normal"
    print(f"[{col.upper()}] {status} | Actual: {metrics['actual_value']} | Expected Range: {metrics['expected_range']}")