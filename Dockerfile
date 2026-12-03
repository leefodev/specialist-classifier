FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

COPY requirements-docker.txt .

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements-docker.txt

RUN mkdir -p /app/models \
    /app/data/processed/features \
    /app/deployment/static

COPY deployment/ /app/deployment/

COPY models/best_model_int8.onnx /app/models/best_model_int8.onnx

COPY data/processed/features/tfidf_vectorizer.joblib \
     /app/data/processed/features/tfidf_vectorizer.joblib

EXPOSE 8000

CMD ["uvicorn", "deployment.app:app", "--host", "0.0.0.0", "--port", "8000"]