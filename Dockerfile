# Use a slim but stable Python base
FROM python:3.11-slim

# Prevent Python from writing pyc files & buffering logs
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Set working directory
WORKDIR /app

# Install system dependencies commonly needed for pandas / pyarrow
RUN apt-get update && apt-get install -y \
    build-essential \
    curl \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Copy dependency file first (better Docker caching)
# If you don't have requirements.txt yet, see note below
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of the project
COPY . .

# Make shell script executable
RUN chmod +x run_pipeline.sh

# Default command: run the full pipeline
CMD ["./run_pipeline.sh"]
