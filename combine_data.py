import pandas as pd
from pathlib import Path

# Paths
raw_dir = Path("data/raw")          # folder with source CSV files
processed_dir = Path("data/processed")
processed_dir.mkdir(parents=True, exist_ok=True)

output_file = processed_dir / "bike_rentals_combined.parquet"

# Read and combine all CSVs with full schema
dfs = []
for csv_file in raw_dir.glob("*.csv"):
    df = pd.read_csv(
        csv_file,
        usecols=[
            "Rental Id",
            "Duration",
            "Bike Id",
            "End Date",
            "EndStation Id",
            "EndStation Name",
            "Start Date",
            "StartStation Id",
            "StartStation Name",
        ]
    )
    dfs.append(df)

combined_df = pd.concat(dfs, ignore_index=True)

# Save as Parquet
combined_df.to_parquet(output_file, engine="pyarrow", compression="snappy")

print(f"Saved combined file to: {output_file}")
