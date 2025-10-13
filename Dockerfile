# ===============================
# Dockerfile for Dental Flask API
# ===============================
FROM python:3.10-slim

# Install system dependencies
RUN apt-get update && apt-get install -y git libgl1 && rm -rf /var/lib/apt/lists/*

# Set work directory
WORKDIR /app

# Copy only requirements first (for caching)
COPY requirements.txt .

# Install dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy app files
COPY . .

# Expose port for Flask
EXPOSE 5000

# Run the Flask app
CMD ["python", "app.py"]
