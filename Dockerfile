FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ src/

# Run as a normal user. /mlflow holds the tracking database and artifacts.
RUN useradd --create-home appuser && mkdir -p /mlflow && chown appuser /mlflow
USER appuser
