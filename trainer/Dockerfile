FROM python:3.10-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY train_model.py .

# default args can be overridden in docker-compose
CMD ["python", "train_model.py", "--data_dir", "/data", "--model_out", "/models", "--mlflow_uri", "http://mlflow:5000", "--epochs", "8"]
