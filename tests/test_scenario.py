# cách chạy kiểm thử: 
# python -m unittest discover -s tests -v  

import json
import unittest
from unittest.mock import MagicMock, patch

from langgraph.types import Command

import app.agents.advisor as advisor_module
import app.core.workflow as workflow_module
from app.core.workflow import build_diabetes_graph


SAMPLE_EVIDENCE = {
    "evidence": [
        {
            "chunk_id": "src_1__1_nguyen_tac_dinh_duong",
            "title": "Nguyên tắc dinh dưỡng cho người tiểu đường",
            "content": "Giảm tinh bột, ưu tiên thực phẩm chỉ số đường huyết thấp và tập luyện 30-40 phút mỗi ngày.",
            "relation": "LOI_KHUYEN",
            "disease": "Tiểu đường",
            "source": "Vinmec",
            "url": "https://www.vinmec.com/vie/bai-viet/thuc-don-7-ngay-cho-nguoi-tieu-duong-vi",
            "score": 0.85,
        }
    ],
    "graph_edges": [
        {
            "from": "Tiểu đường",
            "relation": "LOI_KHUYEN",
            "to": "src_1__1_nguyen_tac_dinh_duong",
            "source_node": "Vinmec",
        }
    ],
}


class DiabetesWorkflowScenarioTests(unittest.TestCase):
    def setUp(self):
        self.mock_retriever = MagicMock()
        self.mock_retriever.search_with_relation_filter.return_value = SAMPLE_EVIDENCE

        self.retriever_patcher = patch.object(
            workflow_module,
            "Neo4jKnowledgeRetriever",
            return_value=self.mock_retriever,
        )
        self.retriever_patcher.start()
        self.graph = build_diabetes_graph(llm_enabled=False)

    def tearDown(self):
        self.retriever_patcher.stop()

    def _base_input(self, question: str) -> dict:
        return {
            "question": question,
            "model_id": "decision_tree",
            "patient": {},
            "extracted_fields": {},
            "missing_fields": [],
            "patient_complete": False,
            "awaiting_input": False,
            "retrieval_rounds": 0,
            "revision_rounds": 0,
            "current_turn_steps": 0,
            "trace": [],
            "steps": [],
            "errors": [],
        }

    def test_kb1_complete_profile_high_risk(self):
        """KB1: Hồ sơ đầy đủ 5 chỉ số -> Chạy trọn luồng tới Advisor & Critic."""
        config = {"configurable": {"thread_id": "test-kb1"}}
        query = (
            "Tôi 52 tuổi, mang thai 4 lần, đường huyết Glucose 168 mg/dL, "
            "huyết áp 82 mmHg, chỉ số BMI 33.4. Đánh giá giúp tôi."
        )

        result = self.graph.invoke(self._base_input(query), config=config)

        self.assertTrue(result["patient_complete"])
        self.assertEqual(result["patient"]["Age"], 52)
        self.assertEqual(result["patient"]["Pregnancies"], 4)
        self.assertEqual(result["patient"]["Glucose"], 168.0)
        self.assertEqual(result["patient"]["BloodPressure"], 82.0)
        self.assertEqual(result["patient"]["BMI"], 33.4)

        self.assertEqual(result["risk"]["prediction"], 1)
        self.assertIn("nguy cơ cao", result["risk"]["risk_group"].lower())
        self.assertEqual(
            result["trace"],
            [
                "supervisor", "intake",
                "supervisor", "risk",
                "supervisor", "knowledge",
                "supervisor", "advisor",
                "supervisor", "critic",
                "supervisor",
            ],
        )
        self.assertTrue(result["critique"]["passed"])

    def test_kb2_and_kb2b_interrupt_and_resume(self):
        """KB2 & KB2b: Thiếu 3 trường -> Tạm dừng Interrupt -> Bổ sung & Resume trên cùng thread_id."""
        config = {"configurable": {"thread_id": "test-kb2-resume"}}
        query = "Tôi 35 tuổi, đường huyết Glucose 115 mg/dL."

        # --- Kịch bản 2: Chạy lần đầu thiếu 3 trường -> Kích hoạt Interrupt ---
        interrupted_state = self.graph.invoke(self._base_input(query), config=config)

        self.assertIn("__interrupt__", interrupted_state)
        payload = interrupted_state["__interrupt__"][0].value
        self.assertEqual(payload["type"], "need_input")
        self.assertEqual(
            payload["missing_fields"],
            ["Pregnancies", "BloodPressure", "BMI"],
        )

        # --- Kịch bản 2b: Gửi bổ sung 3 chỉ số còn thiếu trên cùng thread_id ---
        resumed_state = self.graph.invoke(
            Command(
                resume={
                    "Pregnancies": 1,
                    "BloodPressure": 70,
                    "BMI": 22.5,
                }
            ),
            config=config,
        )

        self.assertNotIn("__interrupt__", resumed_state)
        self.assertTrue(resumed_state["patient_complete"])
        self.assertEqual(resumed_state["patient"]["Pregnancies"], 1)
        self.assertEqual(resumed_state["patient"]["BloodPressure"], 70.0)
        self.assertEqual(resumed_state["patient"]["BMI"], 22.5)
        self.assertEqual(
            resumed_state["trace"],
            [
                "supervisor", "intake",
                "supervisor", "risk",
                "supervisor", "knowledge",
                "supervisor", "advisor",
                "supervisor", "critic",
                "supervisor",
            ],
        )
        self.assertTrue(resumed_state["critique"]["passed"])

    def test_kb3_emergency_glucose_triggers_critic_revision_loop(self):
        """KB3: Glucose = 268 (>250) -> Advisor bỏ sót cảnh báo lần 1 -> Critic từ chối -> Advisor viết lại đạt chuẩn."""
        draft_round_1 = {
            "message": {
                "content": json.dumps(
                    {
                        "danh_gia_nguy_co": "Mô hình dự báo nguy cơ cao với xác suất 88%, đường huyết 268 mg/dL.",
                        "khuyen_nghi": "Cần giảm tinh bột, tăng cường chất xơ và tập luyện đều đặn mỗi ngày (Nguồn: Vinmec).",
                    },
                    ensure_ascii=False,
                )
            }
        }
        draft_round_2 = {
            "message": {
                "content": json.dumps(
                    {
                        "danh_gia_nguy_co": "CẢNH BÁO KHẨN CẤP: Đường huyết 268 mg/dL vượt ngưỡng an toàn (>250 mg/dL), nguy cơ cao 88%.",
                        "khuyen_nghi": "Cần đến ngay cơ sở y tế để kiểm tra và tuân thủ chế độ dinh dưỡng theo hướng dẫn (Nguồn: Vinmec).",
                    },
                    ensure_ascii=False,
                )
            }
        }

        with patch.object(
            advisor_module.ollama,
            "chat",
            side_effect=[draft_round_1, draft_round_2],
        ) as mock_ollama_chat:
            graph_with_llm = build_diabetes_graph(llm_enabled=True)
            config = {"configurable": {"thread_id": "test-kb3-emergency"}}
            query = (
                "Tôi 55 tuổi, mang thai 3 lần, đường huyết Glucose 268 mg/dL, "
                "huyết áp 85 mmHg, chỉ số BMI 31.2."
            )

            result = graph_with_llm.invoke(self._base_input(query), config=config)

            self.assertEqual(mock_ollama_chat.call_count, 2)
            self.assertEqual(result["revision_rounds"], 1)
            self.assertEqual(
                result["trace"],
                [
                    "supervisor", "intake",
                    "supervisor", "risk",
                    "supervisor", "knowledge",
                    "supervisor", "advisor",
                    "supervisor", "critic",
                    "supervisor", "advisor",
                    "supervisor", "critic",
                    "supervisor",
                ],
            )
            self.assertTrue(result["critique"]["passed"])
            self.assertIn("cảnh báo", result["advice_draft"].lower())


if __name__ == "__main__":
    unittest.main()