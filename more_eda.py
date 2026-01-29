# =====================================================
# More EDA
# =====================================================

import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import calendar
import seaborn as sns
import numpy as np
import warnings
warnings.filterwarnings("ignore")

# -------------------------
# Paths
# -------------------------
DATA_PATH = Path("data/processed/bike_rentals_combined.parquet")
FIG_PATH = Path("outputs/polished_figures")
SLIDE_PATH = Path("outputs/London_Cycling_EDA_Exec_Deck_Polished.pptx")

FIG_PATH.mkdir(parents=True, exist_ok=True)
SLIDE_PATH.parent.mkdir(parents=True, exist_ok=True)

# -------------------------
# Load & Clean
# -------------------------
df = pd.read_parquet(DATA_PATH)

df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

# Fix dayfirst
df["start_date"] = pd.to_datetime(df["start_date"], dayfirst=True)
df["end_date"] = pd.to_datetime(df["end_date"], dayfirst=True)

df = df[(df["duration"] > 0) & (df["end_date"] >= df["start_date"])]

df["trip_minutes"] = df["duration"] / 60
df["hour"] = df["start_date"].dt.hour
df["day_of_week"] = df["start_date"].dt.dayofweek
df["month"] = df["start_date"].dt.month

# Map weekdays and months
dow_map = {0:'Monday',1:'Tuesday',2:'Wednesday',3:'Thursday',4:'Friday',5:'Saturday',6:'Sunday'}
month_map = {i: pd.to_datetime(str(i), format='%m').strftime('%B') for i in range(1,13)}
df["day_of_week_name"] = df["day_of_week"].map(dow_map)
df["month_name"] = df["month"].map(month_map)

# -------------------------
# Helper to save figures
# -------------------------
def save_fig(filename):
    plt.tight_layout()
    plt.savefig(FIG_PATH / filename, dpi=150)
    plt.close()

# -------------------------
# 1. Trips by Hour
# -------------------------
hourly = df.groupby("hour").size()
plt.figure(figsize=(10,5))
sns.lineplot(x=hourly.index, y=hourly.values, marker='o', color='royalblue')
plt.title("Trips by Hour of Day", fontsize=16, weight='bold')
plt.xlabel("Hour of Day", fontsize=12)
plt.ylabel("Number of Trips", fontsize=12)
plt.xticks(range(0,24))
plt.grid(True, linestyle='--', alpha=0.5)
plt.fill_between(hourly.index, hourly.values, color='lightblue', alpha=0.3)
save_fig("01_trips_by_hour.png")
plt.show()

# -------------------------
# 2. Trips by Day of Week
# -------------------------
dow_map = {0:'Monday',1:'Tuesday',2:'Wednesday',3:'Thursday',4:'Friday',5:'Saturday',6:'Sunday'}
dow = df.groupby("day_of_week").size()
plt.figure(figsize=(8,5))
sns.barplot(x=[dow_map[i] for i in dow.index], y=dow.values, palette='coolwarm')
plt.title("Trips by Day of Week", fontsize=16, weight='bold')
plt.xlabel("Day of Week", fontsize=12)
plt.ylabel("Number of Trips", fontsize=12)
plt.grid(axis='y', linestyle='--', alpha=0.5)
save_fig("02_trips_by_day.png")
plt.show()

# -------------------------
# 3. Avg Duration by Day
# -------------------------
avg_dur = df.groupby("day_of_week")["trip_minutes"].mean()
plt.figure(figsize=(8,5))
sns.barplot(x=[dow_map[i] for i in avg_dur.index], y=avg_dur.values, palette='magma')
plt.title("Average Trip Duration by Day", fontsize=16, weight='bold')
plt.xlabel("Day of Week", fontsize=12)
plt.ylabel("Average Trip Duration (minutes)", fontsize=12)
plt.grid(axis='y', linestyle='--', alpha=0.5)
save_fig("03_avg_duration.png")
plt.show()

# -------------------------
# 4. Trips by Month
# -------------------------
month_map = {i:calendar.month_name[i] for i in range(1,13)}
monthly = df.groupby("month").size()
plt.figure(figsize=(10,5))
sns.lineplot(x=[month_map[i] for i in monthly.index], y=monthly.values, marker='o', color='green')
plt.title("Trips by Month", fontsize=16, weight='bold')
plt.xlabel("Month", fontsize=12)
plt.ylabel("Number of Trips", fontsize=12)
plt.grid(True, linestyle='--', alpha=0.5)
plt.fill_between([month_map[i] for i in monthly.index], monthly.values, color='lightgreen', alpha=0.3)
save_fig("04_trips_by_month.png")
plt.show()

# -------------------------
# 5. Station Imbalance
# -------------------------
starts = df.groupby("startstation_id").size()
ends = df.groupby("endstation_id").size()
station_balance = (starts - ends).fillna(0)
plt.figure(figsize=(8,5))
sns.histplot(station_balance.values, bins=50, kde=True, color='orange')
plt.title("Station Imbalance Distribution", fontsize=16, weight='bold')
plt.xlabel("Net Flow (Starts - Ends)", fontsize=12)
plt.ylabel("Number of Stations", fontsize=12)
plt.grid(True, linestyle='--', alpha=0.5)
save_fig("05_station_imbalance.png")
plt.show()

# -------------------------
# 6. Bike Usage Distribution
# -------------------------
bike_usage = df.groupby("bike_id").size()
plt.figure(figsize=(8,5))
sns.histplot(bike_usage.values, bins=50, kde=True, color='purple')
plt.title("Bike Usage Distribution", fontsize=16, weight='bold')
plt.xlabel("Trips per Bike", fontsize=12)
plt.ylabel("Number of Bikes", fontsize=12)
plt.grid(True, linestyle='--', alpha=0.5)
save_fig("06_bike_usage.png")
plt.show()

# -------------------------
# 7. Station Imbalance (Net flow: starts - ends)
# -------------------------
starts = df.groupby("startstation_name").size()
ends = df.groupby("endstation_name").size()
station_balance = (starts - ends).fillna(0).sort_values().nlargest(10)
plt.figure()
station_balance.plot(kind='barh', color=['green' if x>=0 else 'red' for x in station_balance])
plt.title("Station Imbalance (Starts - Ends)")
plt.xlabel("Net Flow")
plt.ylabel("Station")
plt.tight_layout()
plt.grid(True, linestyle='--', alpha=0.5)
save_fig("07_net_flow.png")
plt.show()

# -------------------------
# 8. Top OD pairs (Top 10)
# -------------------------
df['od_pair'] = df['startstation_name'] + " → " + df['endstation_name']
top_od = df['od_pair'].value_counts().nlargest(10)
plt.figure()
sns.barplot(x=top_od.values, y=top_od.index, palette="coolwarm")
plt.title("Top 10 Origin-Destination Pairs")
plt.xlabel("Number of Trips")
plt.ylabel("OD Pair")
plt.tight_layout()
plt.grid(True, linestyle='--', alpha=0.5)
save_fig("08_top_od_pairs.png")
plt.show()