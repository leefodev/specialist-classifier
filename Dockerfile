FROM python:3.11-slim

WORKDIR /app

# Системные настройки Python
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Установка зависимостей
COPY requirements-docker.txt .

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements-docker.txt

# Создаём необходимые каталоги
RUN mkdir -p /app/models \
    /app/data/processed/features \
    /app/deployment/static

# Копируем сервер и интерфейс
COPY deployment/ /app/deployment/

# Копируем ONNX-модель
COPY models/best_model_int8.onnx /app/models/best_model_int8.onnx

# Копируем TF-IDF векторизатор
COPY data/processed/features/tfidf_vectorizer.joblib \
     /app/data/processed/features/tfidf_vectorizer.joblib

# Порт приложения
EXPOSE 8000

# Запуск FastAPI
CMD ["uvicorn", "deployment.app:app", "--host", "0.0.0.0", "--port", "8000"]