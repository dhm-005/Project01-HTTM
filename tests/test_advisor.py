import json
import unittest
from unittest.mock import patch

from app.agents.advisor import advisor_node


STATE = {
    "patient": {"Glucose": 148, "BMI": 33.6},
    "risk": {
        "model_label": "Decision Tree",
        "risk_group": "nguy cơ cao",
        "probability": 0.9,
        "feature_impacts": {},
    },
    "evidence": [
        {
            "source": "Vinmec",
            "url": "https://example.test/guidance",
            "content": "Ưu tiên rau xanh và ngũ cốc nguyên hạt.",
        }
    ],
    "question": "Tôi có nguy cơ gì và nên ăn thế nào?",
}


class AdvisorTests(unittest.TestCase):
    @patch("app.graph.advisor.ollama.chat")
    def test_rejects_english_internal_reasoning_and_uses_vietnamese_fallback(self, chat):
        chat.return_value = {
            "message": {
                "content": json.dumps(
                    {
                        "answer": (
                            "Okay, let's tackle this. First, I need to check the evidence. "
                            "The user is asking about diabetes risk."
                        )
                    }
                )
            }
        }

        result = advisor_node(STATE)

        self.assertEqual(result["llm_provider"], "template_fallback")
        self.assertNotIn("Okay, let's tackle", result["advice_draft"])
        self.assertIn("Vinmec", result["advice_draft"])

    @patch("app.graph.advisor.ollama.chat")
    def test_does_not_apply_fasting_glucose_criteria_without_fasting_context(self, chat):
        chat.return_value = {
            "message": {
                "content": json.dumps(
                    {
                        "answer": (
                            "Đánh giá nguy cơ: Theo tiêu chuẩn chẩn đoán, glucose lúc đói "
                            ">=126 mg/dL được chẩn đoán tiểu đường. "
                            "\nKhuyến nghị: Ưu tiên rau xanh theo hướng dẫn Vinmec."
                        )
                    }
                )
            }
        }

        result = advisor_node(STATE)

        self.assertEqual(result["llm_provider"], "template_fallback")
        self.assertNotIn("chẩn đoán", result["advice_draft"].casefold())
        self.assertIn("Ưu tiên rau xanh", result["advice_draft"])

    @patch("app.graph.advisor.ollama.chat")
    def test_accepts_concise_vietnamese_answer_and_requests_structured_output(self, chat):
        answer = (
            "Đánh giá nguy cơ: Mô hình cho thấy nguy cơ cao, không thay thế chẩn đoán. "
            "\nKhuyến nghị: Ưu tiên rau xanh theo hướng dẫn Vinmec."
        )
        chat.return_value = {"message": {"content": json.dumps({"answer": answer})}}

        result = advisor_node(STATE)

        self.assertEqual(result["advice_draft"], answer)
        self.assertEqual(result["llm_provider"], "ollama:qwen3:4b")
        self.assertEqual(chat.call_args.kwargs["think"], False)
        self.assertEqual(chat.call_args.kwargs["format"]["required"], ["answer"])


if __name__ == "__main__":
    unittest.main()
