# ===========================
# 1. Base image
# ===========================
FROM python:3.10-slim

# Prevent Python from buffering stdout/stderr (better logging)
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

# Set working directory
WORKDIR /app

# ===========================
# 2. System dependencies for OpenCV
# ===========================
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libgthread-2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    wget \
    && rm -rf /var/lib/apt/lists/*

# ===========================
# 3. Copy requirements and install Python dependencies
# ===========================
COPY requirements.txt .
RUN pip install --upgrade pip
RUN pip install --no-cache-dir -r requirements.txt

# ===========================
# 4. Pre-download model from Hugging Face (prevents truncated downloads)
# ===========================
RUN mkdir -p /app/model && \
    wget -O /app/model/deeplabv3_best_epoch29.pth \
    https://huggingface.co/crstiannn/deeplab-api/resolve/main/model/deeplabv3_best_epoch29.pth

# ===========================
# 5. Copy app files
# ===========================
COPY . .

# ===========================
# 6. Expose the Flask port (Railway uses dynamic ports)
# ===========================
EXPOSE 8080

# ===========================
# 7. Run Flask app
# ===========================
CMD ["python", "app.py"]
