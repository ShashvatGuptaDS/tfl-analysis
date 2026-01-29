# TfL Cycling Data Analysis

This project analyses Transport for London (TfL) cycling hire data (2019–2021), covering data ingestion, processing, exploratory analysis, and a demand forecasting prototype.

---

## Project Workflow (Quick Start)

Follow the steps below **in order** to reproduce the full analysis.

---

## 1. Download Raw TfL Cycling Data

Use the script below to download all raw cycling data files directly from the TfL website.

```bash
python3 download_tfl_data.py
```

## 2. Combine Raw TfL Cycling Files

Use the script below to merge all raw cycling data files directly into one parquet file.

```bash
python3 combine_data.py
```

## 3. Run Exploratory Data Analysis

Use the produce eda from the combined data.

```bash
python3 eda.py
python3 more_eda.py
```
## 4. Run Demand Forecast Model

Use the combined data to create a prototype model for demand forecasting.

```bash
python3 ds_prototype.py
```

---