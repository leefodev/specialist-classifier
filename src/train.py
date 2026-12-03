from pathlib import Path
import json
import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.sparse import load_npz
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    ConfusionMatrixDisplay
)

# --------------------------------------------------
# 1. Пути проекта
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parents[1]

FEATURES_DIR = PROJECT_DIR / "data" / "processed" / "features"
MODELS_DIR = PROJECT_DIR / "models"
REPORTS_DIR = PROJECT_DIR / "artifacts" / "reports"
MLFLOW_DB = PROJECT_DIR / "mlflow.db"

MLRUNS_DIR = PROJECT_DIR / "mlruns"

MLRUNS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)
MLRUNS_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 2. Загрузка подготовленных данных
# --------------------------------------------------

X_train = load_npz(FEATURES_DIR / "X_train.npz")
X_val = load_npz(FEATURES_DIR / "X_val.npz")
X_test = load_npz(FEATURES_DIR / "X_test.npz")

y_train = np.load(FEATURES_DIR / "y_train.npy", allow_pickle=True)
y_val = np.load(FEATURES_DIR / "y_val.npy", allow_pickle=True)
y_test = np.load(FEATURES_DIR / "y_test.npy", allow_pickle=True)

print("Размеры выборок:")
print("Train:", X_train.shape, y_train.shape)
print("Validation:", X_val.shape, y_val.shape)
print("Test:", X_test.shape, y_test.shape)

# --------------------------------------------------
# 3. Названия классов
# --------------------------------------------------

CLASS_NAMES = {
    "plumber": "Сантехник",
    "cleaner": "Уборщик",
    "it_specialist": "IT-специалист",
    "builder": "Строитель",
    "teacher": "Учитель"
}

CLASS_LABELS = list(CLASS_NAMES.keys())

# Проверяем, что метки в данных соответствуют классам
all_labels = set(y_train) | set(y_val) | set(y_test)

if not all_labels.issubset(set(CLASS_LABELS)):
    raise ValueError(
        f"В данных обнаружены неизвестные метки: "
        f"{all_labels - set(CLASS_LABELS)}"
    )

# --------------------------------------------------
# 4. Функция расчёта метрик
# --------------------------------------------------

def calculate_metrics(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
        "recall_macro": recall_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
        "f1_macro": f1_score(
            y_true, y_pred, average="macro", zero_division=0
        )
    }

# --------------------------------------------------
# 5. Настройка MLflow
# --------------------------------------------------

mlflow.set_tracking_uri(
    f"sqlite:///{MLFLOW_DB.as_posix()}"
)

mlflow.set_experiment("specialist-classification")

# --------------------------------------------------
# 6. Модели для сравнения
# --------------------------------------------------

models = {
    "LogisticRegression": LogisticRegression(
        max_iter=3000,
        C=2.0,
        class_weight="balanced",
        random_state=42
    ),

    "LinearSVC": LinearSVC(
        C=1.0,
        class_weight="balanced",
        random_state=42,
        max_iter=5000
    )
}

# --------------------------------------------------
# 7. Обучение и оценка на validation
# --------------------------------------------------

results = []

for model_name, model in models.items():

    print(f"\nОбучаем модель: {model_name}")

    with mlflow.start_run(run_name=model_name):

        model.fit(X_train, y_train)

        y_val_pred = model.predict(X_val)
        metrics = calculate_metrics(y_val, y_val_pred)

        # Записываем параметры и метрики в MLflow
        mlflow.log_param("model_name", model_name)
        mlflow.log_param("train_size", X_train.shape[0])
        mlflow.log_param("validation_size", X_val.shape[0])
        mlflow.log_param("features_count", X_train.shape[1])

        for metric_name, metric_value in metrics.items():
            mlflow.log_metric(metric_name, float(metric_value))

        # Сохраняем модель-кандидат
        candidate_path = MODELS_DIR / f"{model_name}.joblib"
        joblib.dump(model, candidate_path)

        mlflow.log_artifact(
            str(candidate_path),
            artifact_path="models"
        )

        # Отчёт по классам
        report = classification_report(
            y_val,
            y_val_pred,
            labels=CLASS_LABELS,
            target_names=[
                CLASS_NAMES[label] for label in CLASS_LABELS
            ],
            output_dict=True,
            zero_division=0
        )

        report_path = REPORTS_DIR / f"{model_name}_validation.json"

        with open(report_path, "w", encoding="utf-8") as file:
            json.dump(report, file, ensure_ascii=False, indent=4)

        mlflow.log_artifact(str(report_path))

        # Матрица ошибок
        fig, ax = plt.subplots(figsize=(8, 6))

        ConfusionMatrixDisplay.from_predictions(
            y_val,
            y_val_pred,
            labels=CLASS_LABELS,
            display_labels=[
                CLASS_NAMES[label] for label in CLASS_LABELS
            ],
            xticks_rotation=45,
            cmap="Blues",
            ax=ax
        )

        ax.set_title(f"Validation: {model_name}")
        fig.tight_layout()

        confusion_path = REPORTS_DIR / f"{model_name}_confusion_matrix.png"
        fig.savefig(confusion_path, dpi=150)
        plt.close(fig)

        mlflow.log_artifact(str(confusion_path))

        results.append({
            "model_name": model_name,
            "model": model,
            **metrics
        })

        print("Метрики validation:")
        for name, value in metrics.items():
            print(f"{name}: {value:.4f}")

# --------------------------------------------------
# 8. Выбор лучшей модели
# --------------------------------------------------

results_df = pd.DataFrame([
    {key: value for key, value in result.items() if key != "model"}
    for result in results
])

results_df = results_df.sort_values(
    by="f1_macro",
    ascending=False
)

print("\nСравнение моделей:")
print(results_df.to_string(index=False))

best_model_name = results_df.iloc[0]["model_name"]

best_model = next(
    result["model"]
    for result in results
    if result["model_name"] == best_model_name
)

best_model_path = MODELS_DIR / "best_model.joblib"
joblib.dump(best_model, best_model_path)

results_df.to_csv(
    REPORTS_DIR / "model_comparison.csv",
    index=False,
    encoding="utf-8-sig"
)

print(f"\nЛучшая модель: {best_model_name}")
print(f"Модель сохранена: {best_model_path}")

# --------------------------------------------------
# 9. Финальная оценка на test
# --------------------------------------------------

y_test_pred = best_model.predict(X_test)
test_metrics = calculate_metrics(y_test, y_test_pred)

print("\nФинальные метрики на test:")

for metric_name, metric_value in test_metrics.items():
    print(f"{metric_name}: {metric_value:.4f}")

test_report = classification_report(
    y_test,
    y_test_pred,
    labels=CLASS_LABELS,
    target_names=[
        CLASS_NAMES[label] for label in CLASS_LABELS
    ],
    output_dict=True,
    zero_division=0
)

test_report_path = REPORTS_DIR / "best_model_test_report.json"

with open(test_report_path, "w", encoding="utf-8") as file:
    json.dump(test_report, file, ensure_ascii=False, indent=4)

# Матрица ошибок на тестовой выборке
fig, ax = plt.subplots(figsize=(8, 6))

ConfusionMatrixDisplay.from_predictions(
    y_test,
    y_test_pred,
    labels=CLASS_LABELS,
    display_labels=[
        CLASS_NAMES[label] for label in CLASS_LABELS
    ],
    xticks_rotation=45,
    cmap="Blues",
    ax=ax
)

ax.set_title(f"Test: {best_model_name}")
fig.tight_layout()

test_confusion_path = REPORTS_DIR / "best_model_test_confusion_matrix.png"
fig.savefig(test_confusion_path, dpi=150)
plt.show()
plt.close(fig)

# Сохраняем финальные метрики
with open(
    REPORTS_DIR / "best_model_test_metrics.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(test_metrics, file, ensure_ascii=False, indent=4)

print("\nЭтап 4 завершён!")