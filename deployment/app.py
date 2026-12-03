from pathlib import Path
import re
import time

import joblib
import numpy as np
import onnxruntime as ort

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from scipy.sparse import csr_matrix


# --------------------------------------------------
# 1. Пути проекта
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parents[1]

MODEL_PATH = PROJECT_DIR / "models" / "best_model_int8.onnx"

VECTORIZER_PATH = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "features"
    / "tfidf_vectorizer.joblib"
)

STATIC_DIR = Path(__file__).resolve().parent / "static"


# --------------------------------------------------
# 2. Названия классов
# --------------------------------------------------

CLASS_NAMES = {
    "builder": "Строитель",
    "cleaner": "Уборщик",
    "it_specialist": "IT-специалист",
    "plumber": "Сантехник",
    "teacher": "Учитель"
}

# Порядок соответствует model.classes_ из sklearn
CLASS_LABELS = [
    "builder",
    "cleaner",
    "it_specialist",
    "plumber",
    "teacher"
]


# --------------------------------------------------
# 3. Загрузка моделей
# --------------------------------------------------

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Не найдена ONNX-модель: {MODEL_PATH}")

if not VECTORIZER_PATH.exists():
    raise FileNotFoundError(
        f"Не найден TF-IDF векторизатор: {VECTORIZER_PATH}"
    )

vectorizer = joblib.load(VECTORIZER_PATH)

session = ort.InferenceSession(
    str(MODEL_PATH),
    providers=["CPUExecutionProvider"]
)

input_name = session.get_inputs()[0].name


# --------------------------------------------------
# 4. Создание FastAPI
# --------------------------------------------------

app = FastAPI(
    title="Specialist Classifier",
    description="Классификация заявок по типу специалиста",
    version="1.0.0"
)


# --------------------------------------------------
# 5. Схема входного запроса
# --------------------------------------------------

class PredictionRequest(BaseModel):
    text: str = Field(
        min_length=3,
        max_length=3000,
        description="Описание проблемы"
    )


# --------------------------------------------------
# 6. Очистка текста
# --------------------------------------------------

def clean_text(text: str) -> str:
    text = text.lower()

    text = re.sub(
        r"https?://\S+|www\.\S+",
        " ",
        text
    )

    text = re.sub(
        r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b",
        " ",
        text
    )

    text = re.sub(
        r"[^а-яёa-z0-9\s]",
        " ",
        text
    )

    text = re.sub(r"\s+", " ", text).strip()

    return text


# --------------------------------------------------
# 7. Главная страница
# --------------------------------------------------

@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


# --------------------------------------------------
# 8. Проверка состояния приложения
# --------------------------------------------------

@app.get("/health")
def health():
    return {
        "status": "ok",
        "model": MODEL_PATH.name
    }


# --------------------------------------------------
# 9. Предсказание специалиста
# --------------------------------------------------

@app.post("/predict")
def predict(request: PredictionRequest):

    original_text = request.text.strip()

    if not original_text:
        raise HTTPException(
            status_code=400,
            detail="Введите описание проблемы"
        )

    cleaned_text = clean_text(original_text)

    if not cleaned_text:
        raise HTTPException(
            status_code=400,
            detail="После очистки текста не осталось символов"
        )

    # TF-IDF преобразование
    features = vectorizer.transform([cleaned_text])

    # ONNX Runtime принимает плотный float32-массив
    input_array = features.toarray().astype(np.float32)

    # Предсказание
    start_time = time.perf_counter()

    output = session.run(
        None,
        {input_name: input_array}
    )

    elapsed_ms = (time.perf_counter() - start_time) * 1000

    predicted_index = int(np.asarray(output[0]).reshape(-1)[0])

    if predicted_index < 0 or predicted_index >= len(CLASS_LABELS):
        raise HTTPException(
            status_code=500,
            detail="Модель вернула неизвестный класс"
        )

    predicted_label = CLASS_LABELS[predicted_index]

    return {
        "input_text": original_text,
        "cleaned_text": cleaned_text,
        "class": predicted_label,
        "specialist": CLASS_NAMES[predicted_label],
        "inference_time_ms": round(elapsed_ms, 3)
    }


# --------------------------------------------------
# 10. Статические файлы
# --------------------------------------------------

app.mount(
    "/static",
    StaticFiles(directory=STATIC_DIR),
    name="static"
)