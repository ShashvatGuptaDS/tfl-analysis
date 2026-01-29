"""
Comprehensive Bike Rental Analysis for Business Expansion
This script analyzes bike rental data to extract strategic insights
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from datetime import datetime
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

def save_fig(filename, dpi=300):
    """Save figure with high quality"""
    plt.savefig(FIG_PATH / filename, dpi=dpi, bbox_inches='tight')
    print(f"Saved: {filename}")

def load_data(filepath):
    """Load parquet file and parse dates"""
    print("Loading data...")
    df = pd.read_parquet(filepath)
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")
    
    # Parse dates
    df['start_date'] = pd.to_datetime(df['start_date'], dayfirst=True)
    df['end_date'] = pd.to_datetime(df['end_date'], dayfirst=True)
    
    # Extract time features
    df['start_hour'] = df['start_date'].dt.hour
    df['end_hour'] = df['end_date'].dt.hour
    df['start_day_of_week'] = df['start_date'].dt.dayofweek  # 0=Monday
    df['start_month'] = df['start_date'].dt.month
    df['is_weekend'] = df['start_day_of_week'].isin([5, 6])
    df = df[(df["duration"] > 0) & (df["end_date"] >= df["start_date"])]
    
    # duration in minutes
    if 'duration' in df.columns:
        # Check if duration is already in seconds or needs conversion
        df['duration_minutes'] = df['duration'] / 60 if df['duration'].mean() > 100 else df['duration']
    
    print(f"Loaded {len(df):,} rental records")
    print(f"Date range: {df['start_date'].min()} to {df['start_date'].max()}")
    return df

# ==========================================
# 1. STATION IMBALANCE ANALYSIS
# ==========================================

def analyze_station_imbalance(df):
    """Analyze net flow at each station"""
    print("\n" + "="*60)
    print("1. STATION IMBALANCE ANALYSIS")
    print("="*60)
    print("debug:",df.columns)
    starts = df.groupby("startstation_name").size()
    ends = df.groupby("endstation_name").size()
    station_balance = (starts - ends).fillna(0).sort_values()
    
    # Top 15 exporters (positive) and importers (negative)
    fig, axes = plt.subplots(1, 2, figsize=(16, 8))
    
    # Top exporters (net outflow)
    top_exporters = station_balance.nlargest(15)
    axes[0].barh(range(len(top_exporters)), top_exporters.values, color='green', alpha=0.7)
    axes[0].set_yticks(range(len(top_exporters)))
    axes[0].set_yticklabels(top_exporters.index, fontsize=9)
    axes[0].set_xlabel("Net Flow (Starts - Ends)", fontsize=11)
    axes[0].set_title("Top 15 ORIGIN Stations (Net Exporters)\nBikes Leave > Arrive", 
                     fontsize=12, fontweight='bold')
    axes[0].grid(True, linestyle='--', alpha=0.5, axis='x')
    axes[0].axvline(0, color='black', linewidth=0.8)
    
    # Top importers (net inflow)
    top_importers = station_balance.nsmallest(15)
    axes[1].barh(range(len(top_importers)), top_importers.values, color='red', alpha=0.7)
    axes[1].set_yticks(range(len(top_importers)))
    axes[1].set_yticklabels(top_importers.index, fontsize=9)
    axes[1].set_xlabel("Net Flow (Starts - Ends)", fontsize=11)
    axes[1].set_title("Top 15 DESTINATION Stations (Net Importers)\nBikes Arrive > Leave", 
                     fontsize=12, fontweight='bold')
    axes[1].grid(True, linestyle='--', alpha=0.5, axis='x')
    axes[1].axvline(0, color='black', linewidth=0.8)
    
    plt.tight_layout()
    save_fig("01_station_imbalance_full.png")
    plt.show()
    
    # Print statistics
    print(f"\nTop 5 Exporter Stations (Need constant restocking):")
    for station, flow in top_exporters.head().items():
        print(f"  {station}: +{flow:,.0f} bikes")
    
    print(f"\nTop 5 Importer Stations (Accumulate bikes):")
    for station, flow in top_importers.head().items():
        print(f"  {station}: {flow:,.0f} bikes")
    
    return station_balance

# ==========================================
# 2. TIME-BASED PATTERNS
# ==========================================

def analyze_temporal_patterns(df, station_balance):
    """Analyze when imbalances occur"""
    print("\n" + "="*60)
    print("2. TEMPORAL PATTERN ANALYSIS")
    print("="*60)
    
    # Get top 5 exporter and importer stations
    top_exporters = station_balance.nlargest(5).index.tolist()
    top_importers = station_balance.nsmallest(5).index.tolist()
    
    # Hourly patterns for exporters
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    
    # 2a: Hourly departures from top exporters
    exporter_data = df[df['startstation_name'].isin(top_exporters)]
    hourly_starts = exporter_data.groupby(['start_hour', 'startstation_name']).size().unstack(fill_value=0)
    
    axes[0, 0].plot(hourly_starts.index, hourly_starts.values, marker='o', linewidth=2, markersize=4)
    axes[0, 0].set_xlabel("Hour of Day", fontsize=11)
    axes[0, 0].set_ylabel("Number of Trip Starts", fontsize=11)
    axes[0, 0].set_title("Hourly Departures from Top 5 Exporter Stations", 
                         fontsize=12, fontweight='bold')
    axes[0, 0].legend(hourly_starts.columns, fontsize=8, loc='upper left')
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].set_xticks(range(0, 24, 2))
    
    # 2b: Hourly arrivals at top importers
    importer_data = df[df['endstation_name'].isin(top_importers)]
    hourly_ends = importer_data.groupby(['end_hour', 'endstation_name']).size().unstack(fill_value=0)
    
    axes[0, 1].plot(hourly_ends.index, hourly_ends.values, marker='s', linewidth=2, markersize=4)
    axes[0, 1].set_xlabel("Hour of Day", fontsize=11)
    axes[0, 1].set_ylabel("Number of Trip Ends", fontsize=11)
    axes[0, 1].set_title("Hourly Arrivals at Top 5 Importer Stations", 
                         fontsize=12, fontweight='bold')
    axes[0, 1].legend(hourly_ends.columns, fontsize=8, loc='upper left')
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].set_xticks(range(0, 24, 2))
    
    # 2c: Weekday vs Weekend patterns
    weekday_hourly = df[~df['is_weekend']].groupby('start_hour').size()
    weekend_hourly = df[df['is_weekend']].groupby('start_hour').size()
    
    axes[1, 0].plot(weekday_hourly.index, weekday_hourly.values, 
                    marker='o', linewidth=2.5, label='Weekday', color='blue')
    axes[1, 0].plot(weekend_hourly.index, weekend_hourly.values, 
                    marker='s', linewidth=2.5, label='Weekend', color='orange')
    axes[1, 0].set_xlabel("Hour of Day", fontsize=11)
    axes[1, 0].set_ylabel("Total Trip Starts", fontsize=11)
    axes[1, 0].set_title("Weekday vs Weekend Usage Patterns", 
                         fontsize=12, fontweight='bold')
    axes[1, 0].legend(fontsize=10)
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].set_xticks(range(0, 24, 2))
    
    # 2d: Day of week patterns
    day_names = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
    daily_trips = df.groupby('start_day_of_week').size()
    
    colors = ['steelblue']*5 + ['coral']*2
    axes[1, 1].bar(range(7), daily_trips.values, color=colors, alpha=0.7, edgecolor='black')
    axes[1, 1].set_xticks(range(7))
    axes[1, 1].set_xticklabels(day_names, fontsize=10)
    axes[1, 1].set_ylabel("Total Trips", fontsize=11)
    axes[1, 1].set_title("Trip Volume by Day of Week", 
                         fontsize=12, fontweight='bold')
    axes[1, 1].grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    save_fig("02_temporal_patterns.png")
    plt.show()
    
    # Print insights
    peak_hour = df.groupby('start_hour').size().idxmax()
    peak_count = df.groupby('start_hour').size().max()
    print(f"\nPeak usage hour: {peak_hour}:00 with {peak_count:,} trips")
    
    busiest_day = daily_trips.idxmax()
    print(f"Busiest day: {day_names[busiest_day]} with {daily_trips[busiest_day]:,} trips")

# ==========================================
# 3. ROUTE ANALYSIS
# ==========================================

def analyze_routes(df):
    """Analyze most popular routes and corridors"""
    print("\n" + "="*60)
    print("3. ROUTE & CORRIDOR ANALYSIS")
    print("="*60)
    
    # Create route pairs
    df['route'] = df['startstation_name'] + " → " + df['endstation_name']
    
    # Top routes
    top_routes = df['route'].value_counts().head(20)
    
    # Filter out same-station routes for cleaner visualization
    top_routes_filtered = top_routes[~top_routes.index.str.contains('→.*→.*(?=→)')]
    
    fig, axes = plt.subplots(2, 1, figsize=(14, 12))
    
    # 3a: Top 20 routes
    axes[0].barh(range(len(top_routes_filtered.head(20))), 
                 top_routes_filtered.head(20).values, 
                 color='teal', alpha=0.7, edgecolor='black')
    axes[0].set_yticks(range(len(top_routes_filtered.head(20))))
    axes[0].set_yticklabels(top_routes_filtered.head(20).index, fontsize=8)
    axes[0].set_xlabel("Number of Trips", fontsize=11)
    axes[0].set_title("Top 20 Most Popular Routes", fontsize=12, fontweight='bold')
    axes[0].grid(True, alpha=0.3, axis='x')
    
    # 3b: Average duration by top routes
    route_durations = df.groupby('route')['duration_minutes'].agg(['mean', 'count'])
    top_route_durations = route_durations.loc[top_routes_filtered.head(15).index]
    
    axes[1].barh(range(len(top_route_durations)), 
                 top_route_durations['mean'].values, 
                 color='coral', alpha=0.7, edgecolor='black')
    axes[1].set_yticks(range(len(top_route_durations)))
    axes[1].set_yticklabels(top_route_durations.index, fontsize=8)
    axes[1].set_xlabel("Average duration (minutes)", fontsize=11)
    axes[1].set_title("Average Trip duration for Top 15 Routes", fontsize=12, fontweight='bold')
    axes[1].grid(True, alpha=0.3, axis='x')
    
    plt.tight_layout()
    save_fig("03_route_analysis.png")
    plt.show()
    
    # Print top routes
    print("\nTop 10 Most Popular Routes:")
    for i, (route, count) in enumerate(top_routes.head(10).items(), 1):
        avg_duration = df[df['route'] == route]['duration_minutes'].mean()
        print(f"  {i}. {route}")
        print(f"     Trips: {count:,} | Avg duration: {avg_duration:.1f} min")
    
    return top_routes

# ==========================================
# 4. TRIP duration ANALYSIS
# ==========================================

def analyze_trip_duration(df, station_balance):
    """Analyze trip durations and patterns"""
    print("\n" + "="*60)
    print("4. TRIP duration ANALYSIS")
    print("="*60)
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    
    # 4a: Distribution of trip durations (capped for visualization)
    duration_capped = df['duration_minutes'].clip(upper=60)
    axes[0, 0].hist(duration_capped, bins=60, color='skyblue', edgecolor='black', alpha=0.7)
    axes[0, 0].set_xlabel("duration (minutes, capped at 60)", fontsize=11)
    axes[0, 0].set_ylabel("Frequency", fontsize=11)
    axes[0, 0].set_title("Distribution of Trip durations", fontsize=12, fontweight='bold')
    axes[0, 0].grid(True, alpha=0.3, axis='y')
    
    # 4b: Average duration by hour
    hourly_duration = df.groupby('start_hour')['duration_minutes'].mean()
    axes[0, 1].plot(hourly_duration.index, hourly_duration.values, 
                    marker='o', linewidth=2.5, color='green', markersize=6)
    axes[0, 1].set_xlabel("Hour of Day", fontsize=11)
    axes[0, 1].set_ylabel("Average duration (minutes)", fontsize=11)
    axes[0, 1].set_title("Average Trip duration by Hour", fontsize=12, fontweight='bold')
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].set_xticks(range(0, 24, 2))
    
    # 4c: Weekday vs Weekend duration
    weekday_weekend_duration = df.groupby('is_weekend')['duration_minutes'].mean()
    labels = ['Weekday', 'Weekend']
    colors_bar = ['steelblue', 'coral']
    axes[1, 0].bar(labels, weekday_weekend_duration.values, 
                   color=colors_bar, alpha=0.7, edgecolor='black', width=0.6)
    axes[1, 0].set_ylabel("Average duration (minutes)", fontsize=11)
    axes[1, 0].set_title("Average Trip duration: Weekday vs Weekend", 
                         fontsize=12, fontweight='bold')
    axes[1, 0].grid(True, alpha=0.3, axis='y')
    
    # 4d: duration by top stations
    top_exporters = station_balance.nlargest(10).index
    top_exporter_durations = df[df['startstation_name'].isin(top_exporters)].groupby('startstation_name')['duration_minutes'].mean().sort_values()
    
    axes[1, 1].barh(range(len(top_exporter_durations)), 
                    top_exporter_durations.values, 
                    color='purple', alpha=0.7, edgecolor='black')
    axes[1, 1].set_yticks(range(len(top_exporter_durations)))
    axes[1, 1].set_yticklabels(top_exporter_durations.index, fontsize=8)
    axes[1, 1].set_xlabel("Average duration (minutes)", fontsize=11)
    axes[1, 1].set_title("Average Trip duration from Top 10 Exporter Stations", 
                         fontsize=12, fontweight='bold')
    axes[1, 1].grid(True, alpha=0.3, axis='x')
    
    plt.tight_layout()
    save_fig("04_duration_analysis.png")
    plt.show()
    
    # Statistics
    print(f"\nTrip duration Statistics:")
    print(f"  Mean: {df['duration_minutes'].mean():.1f} minutes")
    print(f"  Median: {df['duration_minutes'].median():.1f} minutes")
    print(f"  90th percentile: {df['duration_minutes'].quantile(0.9):.1f} minutes")
    
    short_trips = (df['duration_minutes'] < 10).sum()
    medium_trips = ((df['duration_minutes'] >= 10) & (df['duration_minutes'] < 30)).sum()
    long_trips = (df['duration_minutes'] >= 30).sum()
    
    print(f"\nTrip Categories:")
    print(f"  Short (<10 min): {short_trips:,} ({short_trips/len(df)*100:.1f}%)")
    print(f"  Medium (10-30 min): {medium_trips:,} ({medium_trips/len(df)*100:.1f}%)")
    print(f"  Long (>30 min): {long_trips:,} ({long_trips/len(df)*100:.1f}%)")

# ==========================================
# 5. BIKE UTILIZATION ANALYSIS
# ==========================================

def analyze_bike_utilization(df):
    """Analyze bike usage patterns"""
    print("\n" + "="*60)
    print("5. BIKE UTILIZATION ANALYSIS")
    print("="*60)
    
    # Trips per bike
    bike_trips = df.groupby('bike_id').agg({
        'rental_id': 'count',
        'duration_minutes': 'sum'
    }).rename(columns={'rental_id': 'trip_count', 'duration_minutes': 'total_minutes'})
    
    bike_trips['total_hours'] = bike_trips['total_minutes'] / 60
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    
    # 5a: Distribution of trips per bike
    axes[0, 0].hist(bike_trips['trip_count'], bins=50, color='lightgreen', 
                    edgecolor='black', alpha=0.7)
    axes[0, 0].set_xlabel("Number of Trips", fontsize=11)
    axes[0, 0].set_ylabel("Number of Bikes", fontsize=11)
    axes[0, 0].set_title("Distribution of Trips per Bike", fontsize=12, fontweight='bold')
    axes[0, 0].axvline(bike_trips['trip_count'].mean(), color='red', 
                      linestyle='--', linewidth=2, label=f"Mean: {bike_trips['trip_count'].mean():.0f}")
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3, axis='y')
    
    # 5b: Distribution of total usage hours per bike
    axes[0, 1].hist(bike_trips['total_hours'], bins=50, color='lightcoral', 
                    edgecolor='black', alpha=0.7)
    axes[0, 1].set_xlabel("Total Usage Hours", fontsize=11)
    axes[0, 1].set_ylabel("Number of Bikes", fontsize=11)
    axes[0, 1].set_title("Distribution of Total Usage Hours per Bike", 
                         fontsize=12, fontweight='bold')
    axes[0, 1].axvline(bike_trips['total_hours'].mean(), color='red', 
                      linestyle='--', linewidth=2, label=f"Mean: {bike_trips['total_hours'].mean():.0f}h")
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3, axis='y')
    
    # 5c: Top 20 most used bikes
    top_bikes = bike_trips.nlargest(20, 'trip_count')
    axes[1, 0].barh(range(len(top_bikes)), top_bikes['trip_count'].values, 
                    color='gold', alpha=0.7, edgecolor='black')
    axes[1, 0].set_yticks(range(len(top_bikes)))
    axes[1, 0].set_yticklabels([f"Bike {bid}" for bid in top_bikes.index], fontsize=8)
    axes[1, 0].set_xlabel("Number of Trips", fontsize=11)
    axes[1, 0].set_title("Top 20 Most Used Bikes (by trip count)", 
                         fontsize=12, fontweight='bold')
    axes[1, 0].grid(True, alpha=0.3, axis='x')
    
    # 5d: Utilization efficiency (trips per hour in service)
    # Assuming bikes have been in service for the entire date range
    date_range_days = (df['start_date'].max() - df['start_date'].min()).days
    bike_trips['avg_trips_per_day'] = bike_trips['trip_count'] / date_range_days
    
    axes[1, 1].scatter(bike_trips['trip_count'], bike_trips['total_hours'], 
                      alpha=0.5, s=30, color='blue')
    axes[1, 1].set_xlabel("Total Trips", fontsize=11)
    axes[1, 1].set_ylabel("Total Usage Hours", fontsize=11)
    axes[1, 1].set_title("Bike Utilization: Trips vs Hours", 
                         fontsize=12, fontweight='bold')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    save_fig("05_bike_utilization.png")
    plt.show()
    
    # Statistics
    print(f"\nBike Utilization Statistics:")
    print(f"  Total unique bikes: {len(bike_trips):,}")
    print(f"  Average trips per bike: {bike_trips['trip_count'].mean():.1f}")
    print(f"  Average usage hours per bike: {bike_trips['total_hours'].mean():.1f}h")
    print(f"  Most used bike: {bike_trips['trip_count'].idxmax()} with {bike_trips['trip_count'].max():,} trips")
    print(f"  Least used bike: {bike_trips['trip_count'].idxmin()} with {bike_trips['trip_count'].min():,} trips")
    
    return bike_trips

# ==========================================
# 6. SEASONAL PATTERNS
# ==========================================

def analyze_seasonal_patterns(df):
    """Analyze monthly and seasonal trends"""
    print("\n" + "="*60)
    print("6. SEASONAL PATTERN ANALYSIS")
    print("="*60)
    
    # Monthly aggregation
    df['year_month'] = df['start_date'].dt.to_period('M')
    monthly_trips = df.groupby('year_month').size()
    monthly_duration = df.groupby('year_month')['duration_minutes'].mean()
    
    fig, axes = plt.subplots(2, 1, figsize=(14, 10))
    
    # 6a: Monthly trip volume
    monthly_trips.plot(kind='bar', ax=axes[0], color='steelblue', alpha=0.7, edgecolor='black')
    axes[0].set_xlabel("Month", fontsize=11)
    axes[0].set_ylabel("Number of Trips", fontsize=11)
    axes[0].set_title("Monthly Trip Volume", fontsize=12, fontweight='bold')
    axes[0].grid(True, alpha=0.3, axis='y')
    axes[0].tick_params(axis='x', rotation=45)
    
    # 6b: Monthly average duration
    monthly_duration.plot(kind='line', ax=axes[1], color='coral', linewidth=2.5, marker='o', markersize=6)
    axes[1].set_xlabel("Month", fontsize=11)
    axes[1].set_ylabel("Average duration (minutes)", fontsize=11)
    axes[1].set_title("Monthly Average Trip duration", fontsize=12, fontweight='bold')
    axes[1].grid(True, alpha=0.3)
    axes[1].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    save_fig("06_seasonal_patterns.png")
    plt.show()
    
    # Statistics
    peak_month = monthly_trips.idxmax()
    low_month = monthly_trips.idxmin()
    print(f"\nSeasonal Insights:")
    print(f"  Peak month: {peak_month} with {monthly_trips[peak_month]:,} trips")
    print(f"  Lowest month: {low_month} with {monthly_trips[low_month]:,} trips")
    print(f"  Seasonal variation: {(monthly_trips.max() - monthly_trips.min()) / monthly_trips.mean() * 100:.1f}%")

# ==========================================
# 7. BUSINESS RECOMMENDATIONS
# ==========================================

def generate_business_report(df, station_balance, bike_trips):
    """Generate strategic business recommendations"""
    print("\n" + "="*60)
    print("7. BUSINESS RECOMMENDATIONS FOR EXPANSION")
    print("="*60)
    
    report = []
    
    # 1. Rebalancing costs
    top_exporters = station_balance.nlargest(10)
    top_importers = station_balance.nsmallest(10)
    total_imbalance = abs(station_balance).sum() / 2  # Divide by 2 to avoid double counting
    
    report.append("\n### 1. OPERATIONAL EFFICIENCY OPPORTUNITIES")
    report.append(f"   • Total daily imbalance to rebalance: ~{total_imbalance:,.0f} bikes")
    report.append(f"   • Top 10 exporters account for {top_exporters.sum():,.0f} excess departures")
    report.append(f"   • Top 10 importers account for {abs(top_importers.sum()):,.0f} excess arrivals")
    report.append(f"   • Estimated rebalancing cost: £{total_imbalance * 2:.2f}/day (assuming £2/bike)")
    report.append(f"     Annual rebalancing cost: £{total_imbalance * 2 * 365:,.2f}")
    
    # 2. Station capacity recommendations
    report.append("\n### 2. STATION CAPACITY RECOMMENDATIONS")
    report.append("   HIGH PRIORITY - Expand these exporter stations:")
    for station, flow in top_exporters.head(5).items():
        report.append(f"   • {station}: +{flow:,.0f} (add 20-30% more docks)")
    
    report.append("\n   MODERATE PRIORITY - Consider downsizing these importer stations:")
    for station, flow in top_importers.head(5).items():
        report.append(f"   • {station}: {flow:,.0f} (bikes accumulate here)")
    
    # 3. Peak hour management
    peak_hour = df.groupby('start_hour').size().idxmax()
    peak_hour_trips = df.groupby('start_hour').size().max()
    off_peak_hour = df.groupby('start_hour').size().idxmin()
    
    report.append("\n### 3. DEMAND MANAGEMENT STRATEGIES")
    report.append(f"   • Peak hour: {peak_hour}:00 with {peak_hour_trips:,} trips")
    report.append(f"   • Off-peak hour: {off_peak_hour}:00")
    report.append("   RECOMMENDATIONS:")
    report.append(f"   • Dynamic pricing: +20% surcharge during {peak_hour-1}:00-{peak_hour+1}:00")
    report.append(f"   • Incentives: -15% discount for trips ending at exporter stations during peak")
    report.append(f"   • Pre-position bikes at exporters by {peak_hour-1}:00 daily")
    
    # 4. Route optimization
    top_routes = df['route'].value_counts().head(5)
    report.append("\n### 4. INFRASTRUCTURE INVESTMENT PRIORITIES")
    report.append("   Focus on these high-traffic corridors:")
    for i, (route, count) in enumerate(top_routes.items(), 1):
        parts = route.split(' → ')
        if len(parts) == 2:
            report.append(f"   {i}. {parts[0]} ↔ {parts[1]}: {count:,} trips")
    report.append("   • Consider adding mid-route stations on these corridors")
    report.append("   • Ensure premium bike availability on these routes")
    
    # 5. Fleet utilization
    underutilized = (bike_trips['trip_count'] < bike_trips['trip_count'].quantile(0.25)).sum()
    highly_utilized = (bike_trips['trip_count'] > bike_trips['trip_count'].quantile(0.75)).sum()
    
    report.append("\n### 5. FLEET OPTIMIZATION")
    report.append(f"   • Total fleet: {len(bike_trips):,} bikes")
    report.append(f"   • Underutilized bikes (<25th percentile): {underutilized:,}")
    report.append(f"   • Highly utilized bikes (>75th percentile): {highly_utilized:,}")
    report.append("   RECOMMENDATIONS:")
    report.append(f"   • Retire or service {underutilized} underutilized bikes")
    report.append(f"   • Purchase {int(highly_utilized * 0.2)} new bikes for high-demand stations")
    report.append(f"   • Prioritize e-bikes at top exporter stations (15% premium, 30% higher margin)")
    
    # 6. Expansion opportunities
    weekday_trips = df[~df['is_weekend']].shape[0]
    weekend_trips = df[df['is_weekend']].shape[0]
    
    report.append("\n### 6. MARKET EXPANSION OPPORTUNITIES")
    report.append(f"   • Weekday trips: {weekday_trips:,} ({weekday_trips/len(df)*100:.1f}%)")
    report.append(f"   • Weekend trips: {weekend_trips:,} ({weekend_trips/len(df)*100:.1f}%)")
    report.append("   RECOMMENDATIONS:")
    if weekday_trips > weekend_trips * 1.5:
        report.append("   • Focus on RESIDENTIAL areas (strong commuter demand)")
        report.append("   • Target neighborhoods similar to Angel, Hoxton, Notting Hill")
        report.append("   • Partner with employers for corporate subscriptions")
    else:
        report.append("   • Focus on TOURIST/LEISURE areas (weekend demand)")
        report.append("   • Add stations near parks, museums, entertainment districts")
    
    # 7. Revenue optimization
    short_trips = (df['duration_minutes'] < 10).sum()
    total_trips = len(df)
    
    report.append("\n### 7. REVENUE OPTIMIZATION")
    report.append(f"   • Short trips (<10 min): {short_trips:,} ({short_trips/total_trips*100:.1f}%)")
    report.append("   RECOMMENDATIONS:")
    report.append("   • Minimum charge of £2 for trips <10 min (capture value)")
    report.append("   • Tiered pricing: £2 base + £0.15/min (vs flat rate)")
    report.append("   • Subscription model for frequent users (>15 trips/month)")
    report.append(f"   • Estimated revenue increase: £{short_trips * 1.5:,.2f}/day from short trip pricing")
    
    # Print report
    for line in report:
        print(line)
    
    # Save report to file
    with open(REPORT_PATH/'business_recommendations.txt', 'w') as f:
        f.write('\n'.join(report))
    print("\n✓ Report saved to: business_recommendations.txt")
    
    return report

# ==========================================
# MAIN EXECUTION
# ==========================================

def main(filepath):
    """Run complete analysis pipeline"""
    print("\n" + "="*70)
    print("COMPREHENSIVE BIKE RENTAL ANALYSIS FOR BUSINESS EXPANSION")
    print("="*70)
    
    # Load data
    df = load_data(filepath)
    
    # Run analyses
    station_balance = analyze_station_imbalance(df)
    analyze_temporal_patterns(df, station_balance)
    analyze_routes(df)
    analyze_trip_duration(df, station_balance)
    bike_trips = analyze_bike_utilization(df)
    analyze_seasonal_patterns(df)
    generate_business_report(df, station_balance, bike_trips)
    
    print("\n" + "="*70)
    print("ANALYSIS COMPLETE! All visualizations and reports generated.")
    print("="*70)
    print("\nGenerated files:")
    print("  1. 01_station_imbalance_full.png")
    print("  2. 02_temporal_patterns.png")
    print("  3. 03_route_analysis.png")
    print("  4. 04_duration_analysis.png")
    print("  5. 05_bike_utilization.png")
    print("  6. 06_seasonal_patterns.png")
    print("  7. business_recommendations.txt")

if __name__ == "__main__":
    # Replace with your parquet file path
    DATA_PATH = Path("data/processed/bike_rentals_combined.parquet")
    FIG_PATH = Path("outputs/charts")
    FIG_PATH.mkdir(parents=True, exist_ok=True)
    REPORT_PATH = Path("outputs/reports")
    REPORT_PATH.mkdir(parents=True, exist_ok=True)
    
    # Check if file exists
    import os
    if not os.path.exists(DATA_PATH):
        print(f"\n❌ ERROR: File '{DATA_PATH}' not found!")
        print("\nPlease update the PARQUET_FILE variable with your actual file path.")
        print("Example: PARQUET_FILE = '/path/to/bike_rentals.parquet'")
    else:
        main(DATA_PATH)