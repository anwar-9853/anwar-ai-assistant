FROM python:3.12-slim

WORKDIR /app

# System dependencies
RUN apt-get update && apt-get install -y \
    curl \
    wget \
    unzip \
    && rm -rf /var/lib/apt/lists/*

# Python dependencies
COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

# Copy application
COPY app.py .
COPY audio ./audio
COPY data ./data
COPY models ./models

# Create directory for generated audio
RUN mkdir -p /app/audio_outputs

# Piper executable
RUN pip install --no-cache-dir piper-tts
# Render web service port
EXPOSE 10000

# Start FastAPI using Render's assigned port
CMD ["sh", "-c", "uvicorn app:api --host 0.0.0.0 --port ${PORT:-10000}"]