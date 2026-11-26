import unittest
from pathlib import Path

import joblib

from app.agents.risk import risk_node


ROOT = Path(__file__).resolve().parents[1]
FEATURES = {
    "Pregnancies": 2,
    "Glucose": 148,
    "BloodPressure": 72,
    "BMI": 33.6,
    "Age": 50,
}


class RiskPredictionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.preprocessor = joblib.load(ROOT / "models" / "pima_preprocessor.sav")
        cls.models = {
            model_id: joblib.load(ROOT / "models" / f"{model_id}.sav")
            for model_id in (
                "decision_tree",
                "random_forest",
                "logistic_regression",
                "knn",
            )
        }

    def test_all_ui_models_predict_with_missing_optional_fields(self):
        for model_id in self.models:
            with self.subTest(model=model_id):
                result = risk_node(
                    {"patient": FEATURES, "model_id": model_id},
                    preprocessor=self.preprocessor,
                    models=self.models,
                )["risk"]
                self.assertIn(result["prediction"], (0, 1))
                self.assertGreaterEqual(result["probability"], 0)
                self.assertLessEqual(result["probability"], 1)
                self.assertEqual(
                    result["imputed_features"],
                    ["SkinThickness", "Insulin", "DiabetesPedigreeFunction"],
                )

    def test_unknown_model_is_rejected(self):
        with self.assertRaises(ValueError):
            risk_node(
                {"patient": FEATURES, "model_id": "not-a-model"},
                preprocessor=self.preprocessor,
                models=self.models,
            )
