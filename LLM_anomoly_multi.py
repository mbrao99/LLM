import torch
import pandas as pd
import numpy as np
from chronos import Chronos2Pipeline

# Load the model - using bfloat16 for memory efficiency
pipeline = Chronos2Pipeline.from_pretrained(
    "amazon/chronos-2",
    device_map="cuda" if torch.cuda.is_available() else "cpu",
    dtype=torch.bfloat16,
)

def check_multivariate_chronos(history_df, new_row, cols):
    contexts = []
    scales = {}
    
    # 1. Normalization (Scale by mean to handle 5000 vs 50)
    for col in cols:
        series = history_df[col].tail(512).values.astype(np.float32)
        mean_val = np.mean(series) if np.mean(series) != 0 else 1.0
        scales[col] = mean_val
        contexts.append(torch.tensor(series / mean_val))
    
    # 2. Reshape to (n_series=1, n_variates=3, history_length=512)
    context_tensor = torch.stack(contexts).unsqueeze(0).to(torch.float32)

    # 3. Predict (Positional arguments)
    with torch.no_grad():
        forecast = pipeline.predict(context_tensor, 1)

    results = {}
    is_global_anomaly = False
    
    # Get the forecast object for the first batch item
    f = forecast[0] 

    for i, col in enumerate(cols):
        # 4. Adaptive Extraction Logic
        ql = f.quantile(0.1)
        qh = f.quantile(0.9)

        # Check dimensions to avoid "invalid index of a 0-dim tensor"
        if ql.ndim == 0: 
            low_norm, high_norm = ql.item(), qh.item()
        elif ql.ndim == 1:
            low_norm, high_norm = ql[i].item(), qh[i].item()
        else:
            low_norm, high_norm = ql[i, 0].item(), qh[i, 0].item()
        
        # Rescale back to original stock price/units
        low = low_norm * scales[col]
        high = high_norm * scales[col]
        
        actual = new_row[col]
        # Flag as anomaly if outside the 10%-90% confidence interval
        anomaly = bool(actual < low or actual > high)
        
        if anomaly:
            is_global_anomaly = True
            
        results[col] = {
            "actual": round(float(actual), 2),
            "expected_range": [round(float(low), 2), round(float(high), 2)],
            "status": "🚨 ANOMALY" if anomaly else "✅ NORMAL"
        }

    return is_global_anomaly, results

# --- Testing with Mock Data ---
historical_data = pd.DataFrame({
    "ind": np.random.normal(5000, 50, 2500),
    "tri": np.random.normal(6000, 60, 2500),
    "nconst": np.random.randint(48, 52, 2500)
})

# Load your data
# historical_data = pd.read_csv("your_stock_data.csv", parse_dates=['date']).sort_values('date')
# Test case: 'tri' has a significant drop (Anomaly)
new_data = {"ind": 5010, "tri": 4500, "nconst": 50} 

is_hit, report = check_multivariate_chronos(historical_data, new_data, ['ind', 'tri', 'nconst'])

print(f"\nGlobal Anomaly Detected: {is_hit}")
for k, v in report.items():
    print(f"{v['status']} {k.upper()}: {v['actual']} | Range: {v['expected_range']}")