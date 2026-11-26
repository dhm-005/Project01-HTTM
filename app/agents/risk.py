import time
from typing import Any, Dict, Mapping

import numpy as np
import pandas as pd

from app.core.agent_state import AgentState

FEATURES = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]

MODEL_LABELS = {
    "decision_tree": "Decision Tree",
    "random_forest": "Random Forest",
    "logistic_regression": "Logistic Regression",
    "knn": "KNN",
}


def risk_node(
    state: AgentState,
    preprocessor: Any,
    models: Mapping[str, Any],
) -> Dict[str, Any]:
    started = time.perf_counter()
    model_id = state.get("model_id", "decision_tree")
    if model_id not in models:
        raise ValueError(f"Unknown risk model: {model_id}")

    patient = state.get("patient") or {}
    row = {
        feature: (
            np.nan
            if patient.get(feature) in (None, "")
            else float(patient[feature])
        )
        for feature in FEATURES
    }
    missing_optional = [
        feature
        for feature in FEATURES
        if feature not in ("Pregnancies", "Glucose", "BloodPressure", "BMI", "Age")
        and np.isnan(row[feature])
    ]

    prepared = preprocessor.transform(pd.DataFrame([row], columns=FEATURES))
    model = models[model_id]
    probabilities = model.predict_proba(prepared)[0]
    classes = list(model.classes_)
    positive_probability = float(probabilities[classes.index(1)])
    prediction = int(model.predict(prepared)[0])

    if hasattr(model, "feature_importances_"):
        importance_values = model.feature_importances_
    elif hasattr(model, "coef_"):
        importance_values = model.coef_[0]
    else:
        importance_values = []
    feature_impacts = {
        feature: round(float(value), 4)
        for feature, value in zip(FEATURES, importance_values)
    }

    result = {
        "model_id": model_id,
        "model_label": MODEL_LABELS[model_id],
        "prediction": prediction,
        "probability": round(positive_probability, 4),
        "risk_group": (
            "Mô hình dự báo nguy cơ cao"
            if prediction == 1
            else "Mô hình dự báo nguy cơ thấp"
        ),
        "feature_impacts": feature_impacts,
        "imputed_features": missing_optional,
        "disclaimer": (
            "Kết quả sàng lọc tham khảo từ bộ dữ liệu Pima, không phải chẩn đoán. "
            "Bộ dữ liệu nghiên cứu chủ yếu ở phụ nữ; chưa xác nhận phù hợp cho mọi nhóm."
        ),
    }
    return {
        "risk": result,
        "trace": ["risk"],
        "steps": [
            {
                "agent": "Risk",
                "status": "ok",
                "time_ms": round((time.perf_counter() - started) * 1000, 2),
            }
        ],
    }
