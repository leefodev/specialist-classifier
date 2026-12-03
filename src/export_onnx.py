from pathlib import Path
import json
import time

import joblib
import numpy as np
import onnx
import onnxruntime as ort

from scipy.sparse import load_npz
from onnx import helper, TensorProto, numpy_helper
from onnxruntime.quantization import quantize_dynamic, QuantType
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# --------------------------------------------------
# 1. Пути проекта
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parents[1]

MODELS_DIR = PROJECT_DIR / "models"
FEATURES_DIR = PROJECT_DIR / "data" / "processed" / "features"
REPORTS_DIR = PROJECT_DIR / "artifacts" / "reports"

MODELS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODELS_DIR / "best_model.joblib"
FP32_PATH = MODELS_DIR / "best_model_fp32.onnx"
INT8_PATH = MODELS_DIR / "best_model_int8.onnx"

# --------------------------------------------------
# 2. Загружаем лучшую модель
# --------------------------------------------------

model = joblib.load(MODEL_PATH)

if model.__class__.__name__ != "LogisticRegression":
    raise TypeError(
        "Этот скрипт рассчитан на LogisticRegression. "
        f"Получена модель: {model.__class__.__name__}"
    )

n_features = model.n_features_in_
classes = model.classes_

print("Модель:", model.__class__.__name__)
print("Количество признаков:", n_features)
print("Классы:", classes)

# --------------------------------------------------
# 3. Создаём ONNX-граф FP32
# --------------------------------------------------

# sklearn: logits = X @ coef_.T + intercept_
# ONNX:    logits = X @ W + B

weights = model.coef_.T.astype(np.float32)
bias = model.intercept_.astype(np.float32)

input_info = helper.make_tensor_value_info(
    "float_input",
    TensorProto.FLOAT,
    [None, n_features]
)

output_info = helper.make_tensor_value_info(
    "class_index",
    TensorProto.INT64,
    [None]
)

weights_initializer = numpy_helper.from_array(
    weights,
    name="weights"
)

bias_initializer = numpy_helper.from_array(
    bias,
    name="bias"
)

nodes = [
    helper.make_node(
        "MatMul",
        ["float_input", "weights"],
        ["linear_output"]
    ),
    helper.make_node(
        "Add",
        ["linear_output", "bias"],
        ["logits"]
    ),
    helper.make_node(
        "ArgMax",
        ["logits"],
        ["class_index"],
        axis=1,
        keepdims=0
    )
]

graph = helper.make_graph(
    nodes,
    "specialist_logistic_regression",
    [input_info],
    [output_info],
    initializer=[weights_initializer, bias_initializer]
)

onnx_model = helper.make_model(
    graph,
    producer_name="specialist-classifier",
    opset_imports=[helper.make_opsetid("", 17)]
)

# Для совместимости с распространёнными версиями ONNX Runtime
onnx_model.ir_version = 10

onnx.checker.check_model(onnx_model)
onnx.save_model(onnx_model, FP32_PATH)

print("\nFP32 ONNX сохранена:", FP32_PATH)

# --------------------------------------------------
# 4. Создаём INT8-версию
# --------------------------------------------------

quantize_dynamic(
    model_input=str(FP32_PATH),
    model_output=str(INT8_PATH),
    weight_type=QuantType.QInt8,
    op_types_to_quantize=["MatMul"]
)

print("INT8 ONNX сохранена:", INT8_PATH)

# --------------------------------------------------
# 5. Загружаем тестовую выборку
# --------------------------------------------------

X_test = load_npz(FEATURES_DIR / "X_test.npz")
y_test = np.load(
    FEATURES_DIR / "y_test.npy",
    allow_pickle=True
)

# ONNX-модель принимает плотный float32-массив
X_test_dense = X_test.toarray().astype(np.float32)

# --------------------------------------------------
# 6. Предсказания исходной sklearn-модели
# --------------------------------------------------

pred_sklearn = model.predict(X_test)

# --------------------------------------------------
# 7. Предсказания ONNX FP32
# --------------------------------------------------

session_fp32 = ort.InferenceSession(
    str(FP32_PATH),
    providers=["CPUExecutionProvider"]
)

input_name = session_fp32.get_inputs()[0].name

pred_fp32_indices = session_fp32.run(
    None,
    {input_name: X_test_dense}
)[0]

pred_fp32 = classes[pred_fp32_indices]

# --------------------------------------------------
# 8. Предсказания ONNX INT8
# --------------------------------------------------

session_int8 = ort.InferenceSession(
    str(INT8_PATH),
    providers=["CPUExecutionProvider"]
)

input_name_int8 = session_int8.get_inputs()[0].name

pred_int8_indices = session_int8.run(
    None,
    {input_name_int8: X_test_dense}
)[0]

pred_int8 = classes[pred_int8_indices]

# --------------------------------------------------
# 9. Сравнение качества
# --------------------------------------------------

def calculate_metrics(y_true, y_pred):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(
            precision_score(
                y_true, y_pred, average="macro", zero_division=0
            )
        ),
        "recall_macro": float(
            recall_score(
                y_true, y_pred, average="macro", zero_division=0
            )
        ),
        "f1_macro": float(
            f1_score(
                y_true, y_pred, average="macro", zero_division=0
            )
        )
    }

results = {
    "sklearn": calculate_metrics(y_test, pred_sklearn),
    "onnx_fp32": calculate_metrics(y_test, pred_fp32),
    "onnx_int8": calculate_metrics(y_test, pred_int8)
}

print("\nМетрики на тестовой выборке:")

for model_name, metrics in results.items():
    print(f"\n{model_name}:")
    for metric_name, value in metrics.items():
        print(f"  {metric_name}: {value:.4f}")

print(
    "\nСовпадение sklearn и FP32:",
    np.mean(pred_sklearn == pred_fp32)
)

print(
    "Совпадение sklearn и INT8:",
    np.mean(pred_sklearn == pred_int8)
)

# --------------------------------------------------
# 10. Размер файлов
# --------------------------------------------------

fp32_size = FP32_PATH.stat().st_size
int8_size = INT8_PATH.stat().st_size

print("\nРазмер моделей:")
print(f"FP32: {fp32_size:,} байт")
print(f"INT8: {int8_size:,} байт")

if fp32_size > 0:
    reduction = (1 - int8_size / fp32_size) * 100
    print(f"Изменение размера: {reduction:.2f}%")

# --------------------------------------------------
# 11. Сохраняем результаты
# --------------------------------------------------

summary = {
    "metrics": results,
    "prediction_agreement": {
        "sklearn_vs_fp32": float(
            np.mean(pred_sklearn == pred_fp32)
        ),
        "sklearn_vs_int8": float(
            np.mean(pred_sklearn == pred_int8)
        )
    },
    "model_sizes_bytes": {
        "fp32": fp32_size,
        "int8": int8_size
    }
}

report_path = REPORTS_DIR / "onnx_comparison.json"

with open(report_path, "w", encoding="utf-8") as file:
    json.dump(summary, file, ensure_ascii=False, indent=4)

print("\nРезультаты сохранены:", report_path)
print("\nЭтап 5: экспорт и проверка завершены!")