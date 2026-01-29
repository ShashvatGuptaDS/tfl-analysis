import time
import random
from pathlib import Path

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import logging

logging.basicConfig(level=logging.INFO)

# -----------------------------
# Config
# -----------------------------
BASE_URL = "https://cycling.data.tfl.gov.uk/usage-stats/"
INPUT_FILE = "tfl_file_list_2019_2021.csv"
FILENAME_COL = "filename"

OUTPUT_DIR = Path("data/raw")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

REQUEST_TIMEOUT = 30  # seconds
MIN_SLEEP = 1.5       # seconds
MAX_SLEEP = 4.0       # seconds

# -----------------------------
# Session with retries
# -----------------------------
def create_session():
    session = requests.Session()

    retry = Retry(
        total=5,
        backoff_factor=1.5,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"]
    )

    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)

    session.headers.update({
        "User-Agent": "TfL-Data-Downloader/1.0 (research; polite usage)",
        "Accept": "*/*"
    })

    return session

# -----------------------------
# Download logic
# -----------------------------
def download_file(session, filename):
    url = f"{BASE_URL}{filename}"
    output_path = OUTPUT_DIR / filename

    if output_path.exists():
        print(f"✓ Skipping (already exists): {filename}")
        return

    print(f"↓ Downloading: {filename}")

    with session.get(url, stream=True, timeout=REQUEST_TIMEOUT) as r:
        r.raise_for_status()

        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):  # 1MB
                if chunk:
                    f.write(chunk)

# -----------------------------
# Main
# -----------------------------
def main():
    df = pd.read_csv(INPUT_FILE)

    if FILENAME_COL not in df.columns:
        raise ValueError(f"Column '{FILENAME_COL}' not found in input file")

    filenames = (
        df[FILENAME_COL]
        .dropna()
        .astype(str)
        .unique()
        .tolist()
    )

    print(f"Found {len(filenames)} files to download")

    session = create_session()

    for i, filename in enumerate(filenames, start=1):
        try:
            print(f"[{i}/{len(filenames)}]")
            download_file(session, filename)

            # Polite sleep with jitter
            time.sleep(random.uniform(MIN_SLEEP, MAX_SLEEP))

        except requests.exceptions.HTTPError as e:
            print(f"✗ HTTP error for {filename}: {e}")
        except requests.exceptions.RequestException as e:
            print(f"✗ Network error for {filename}: {e}")
        except Exception as e:
            print(f"✗ Unexpected error for {filename}: {e}")

    print("✓ Download complete")

if __name__ == "__main__":
    main()