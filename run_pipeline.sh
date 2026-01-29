#!/usr/bin/env bash

echo "======================================"
echo " TfL Cycling Data Analysis Pipeline"
echo "======================================"

# Ensure we're in the project root
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_ROOT"

echo "Using Python version:"
python3 --version

echo ""
echo "Step 1: Downloading raw TfL cycling data..."
python3 download_tfl_data.py

echo ""
echo "Step 2: Combining raw data into Parquet..."
python3 combine_data.py

echo ""
echo "Step 3: Running Exploratory Data Analysis..."
python3 eda.py
python3 more_eda.py

echo ""
echo "Step 4: Running demand forecasting prototype..."
python3 ds_prototype.py

echo ""
echo "✅ Pipeline completed successfully"
