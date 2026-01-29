# ===================================================== 
# Prototype Model: Predict Trips per Station-Hour
# =====================================================
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
import numpy as np

# -------------------------------
# Load & preprocess data
# -------------------------------
def load_data(filepath):
    """Load parquet file and parse dates"""
    print("Loading data...")
    df = pd.read_parquet(filepath)
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")
  
    # Parse dates
    df['start_date'] = pd.to_datetime(df['start_date'], dayfirst=True)
    df['end_date'] = pd.to_datetime(df['end_date'], dayfirst=True)
    
    # Extract time features
    df['hour'] = df['start_date'].dt.hour
    df['day_of_week'] = df['start_date'].dt.dayofweek  # 0=Monday
    df['month'] = df['start_date'].dt.month
    df['is_weekend'] = df['day_of_week'].isin([5, 6])
    
    # Keep only valid trips
    df = df[(df["duration"] > 0) & (df["end_date"] >= df["start_date"])]
    
    # Convert duration to minutes if needed
    if 'duration' in df.columns:
        df['duration_minutes'] = df['duration'] / 60 if df['duration'].mean() > 100 else df['duration']
    
    print(f"Loaded {len(df):,} rental records")
    print(f"Date range: {df['start_date'].min()} to {df['start_date'].max()}")
    return df

# -------------------------------
# Paths
# -------------------------------
DATA_PATH = Path("data/processed/bike_rentals_combined.parquet")

# -------------------------------
# Load data
# -------------------------------
df = load_data(DATA_PATH)

# -------------------------------
# Aggregate trips per station-hour
# -------------------------------
station_hour = df.groupby(
    ["startstation_id", "hour", "day_of_week", "month"]
).size().reset_index(name="trips")

# -------------------------------
# Features & target
# -------------------------------
X = station_hour[["startstation_id", "hour", "day_of_week", "month"]]
y = station_hour["trips"]

# One-hot encode station_id
enc = OneHotEncoder(sparse_output=False)
X_station_encoded = enc.fit_transform(X[["startstation_id"]])
X_other = X[["hour", "day_of_week", "month"]].values
X_final = np.hstack([X_station_encoded, X_other])

# -------------------------------
# Train/test split
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X_final, y, test_size=0.2, random_state=42
)

# -------------------------------
# Train Random Forest
# -------------------------------
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# -------------------------------
# Predict & evaluate
# -------------------------------
y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
print(f"Mean Absolute Error (station-hour trips): {mae:.2f}")