import unittest
from unittest.mock import MagicMock, patch

from app.agents.critic import critic_node
from app.agents.intake import intake_node
from app.agents.supervisor import _decide_next_node
import app.core.workflow as workflow_module
from app.core.workflow import build_diabetes_graph
from app.tools.call_ggai import (
    AdvisorOutput,
    ExtractedIndicators,
    IntakeOutput,
    build_intake_prompt,
)


class IntakeResetTests(unittest.TestCase):
    def setUp(self):
        self.patient = {
            "Pregnancies": 1,
            "Glucose": 110,
            "BloodPressure": 70,
            "BMI": 22.5,
            "Age": 35,
        }

    def _parsed(self, themes):
        return IntakeOutput(
            chu_de=themes,
            chi_so_moi=ExtractedIndicators(),
            can_them=[],
            ans_cho_user="Tôi đã ghi nhận yêu cầu của bạn.",
            tom_tat="Người dùng muốn được tư vấn.",
        )

    def test_reset_clears_profile_and_keeps_question_topic(self):
        with patch(
            "app.agents.intake.call_intake_llm",
            return_value=self._parsed(["RESET_HO_SO", "BUA_AN"]),
        ) as intake_llm:
            result = intake_node(
                {
                    "question": "Xóa hồ sơ cũ và tư vấn ăn uống.",
                    "patient": self.patient,
                    "risk": {"prediction": 1},
                    "evidence": [{"url": "old"}],
                    "citations": [{"url": "old"}],
                    "conversation_summary": "Người dùng muốn giảm tinh bột.",
                },
                model_name="test-model",
            )

        intake_llm.assert_called_once()
        self.assertEqual(result["patient"], {})
        self.assertEqual(result["theme"], ["RESET_HO_SO", "BUA_AN"])
        self.assertEqual(result["risk"], {})
        self.assertEqual(result["evidence"], [])
        self.assertEqual(result["citations"], [])
        self.assertEqual(result["conversation_summary"], "Người dùng muốn được tư vấn.")

    def test_reset_only_returns_confirmation_without_requesting_risk_data(self):
        with patch(
            "app.agents.intake.call_intake_llm",
            return_value=self._parsed(["RESET_HO_SO"]),
        ):
            result = intake_node(
                {
                    "question": "Hãy xóa hồ sơ cũ.",
                    "patient": self.patient,
                    "risk": {"prediction": 1},
                },
                model_name="test-model",
            )

        self.assertEqual(result["patient"], {})
        self.assertEqual(result["theme"], [])
        self.assertFalse(result["awaiting_input"])
        self.assertTrue(result["final_answer"])
        next_node, reason = _decide_next_node(
            {**result, "trace": ["supervisor", "intake", "supervisor"]}
        )
        self.assertEqual((next_node, reason), ("end", "intake_answer"))

    def test_negated_reset_text_does_not_clear_profile_without_reset_topic(self):
        with patch(
            "app.agents.intake.call_intake_llm",
            return_value=self._parsed(["BUA_AN"]),
        ):
            result = intake_node(
                {
                    "question": "Đừng reset hồ sơ, chỉ tư vấn ăn uống.",
                    "patient": self.patient,
                },
                model_name="test-model",
            )

        self.assertEqual(result["patient"], self.patient)
        self.assertEqual(result["theme"], ["BUA_AN"])

    def test_intake_prompt_classifies_reset_alongside_current_topic(self):
        prompt = build_intake_prompt(
            question="Xóa hồ sơ và tư vấn ăn uống.",
            optional_fields=[],
            state={"patient": self.patient, "conversation_summary": ""},
        )

        self.assertIn("RESET_HO_SO", prompt)
        self.assertIn('["RESET_HO_SO", "BUA_AN"]', prompt)
        self.assertIn("Không gắn 'RESET_HO_SO' khi người dùng phủ định", prompt)

    def test_reset_and_diet_topic_complete_without_external_api(self):
        retriever = MagicMock()
        retriever.search_with_relation_filter.return_value = {
            "evidence": [],
            "graph_edges": [],
        }
        with (
            patch.object(workflow_module, "Neo4jKnowledgeRetriever", return_value=retriever),
            patch(
                "app.agents.intake.call_intake_llm",
                return_value=self._parsed(["RESET_HO_SO", "BUA_AN"]),
            ) as intake_llm,
            patch(
                "app.agents.advisor.call_advisor_llm",
                return_value=AdvisorOutput(
                    ans_cho_user=(
                        "Tôi đã xóa hồ sơ cũ. Hãy ưu tiên rau xanh và ngũ cốc nguyên hạt "
                        "trong bữa ăn hằng ngày."
                    ),
                    trich_dan=[],
                    tom_tat="Đã tư vấn ăn uống sau khi làm mới hồ sơ.",
                ),
            ) as advisor_llm,
        ):
            graph = build_diabetes_graph(llm_enabled=True)
            result = graph.invoke(
                {
                    "question": "Xóa hồ sơ cũ và tư vấn ăn uống.",
                    "patient": self.patient,
                    "patient_complete": True,
                    "risk": {"prediction": 1},
                    "evidence": [],
                    "retrieval_rounds": 0,
                    "revision_rounds": 0,
                    "trace": [],
                    "steps": [],
                },
                config={"configurable": {"thread_id": "reset-topic-test"}},
            )

        intake_llm.assert_called_once()
        advisor_llm.assert_called_once()
        self.assertEqual(result["patient"], {})
        self.assertEqual(result["theme"], [])
        self.assertEqual(result["risk"], {})
        self.assertTrue(result["critique"]["passed"])

    def test_non_risk_topic_routes_to_knowledge_without_patient_profile(self):
        next_node, reason = _decide_next_node(
            {
                "theme": ["RESET_HO_SO", "BUA_AN"],
                "patient_complete": False,
                "patient": {},
                "risk": {},
                "evidence": [],
                "trace": ["supervisor", "intake", "supervisor"],
            }
        )

        self.assertEqual((next_node, reason), ("knowledge", "non_risk_topic"))

    def test_complete_risk_request_routes_to_risk_instead_of_q_table(self):
        next_node, reason = _decide_next_node(
            {
                "theme": ["DANH_GIA_NGUY_CO"],
                "patient_complete": True,
                "risk": {},
                "evidence": [],
                "retrieval_rounds": 0,
                "trace": ["supervisor", "intake", "supervisor"],
            }
        )

        self.assertEqual((next_node, reason), ("risk", "risk_assessment_required"))

    def test_missing_q_table_state_falls_back_to_advisor_after_retrieval(self):
        next_node, reason = _decide_next_node(
            {
                "theme": ["BUA_AN"],
                "patient_complete": True,
                "risk": {},
                "evidence": [{"content": "evidence"}],
                "retrieval_rounds": 1,
                "needs_more_evidence": False,
                "trace": ["supervisor", "intake", "supervisor"],
            }
        )

        self.assertEqual(next_node, "advisor")
        self.assertIn("q_table_missing_fallback", reason)

    def test_approved_answer_clears_topics_and_ends_workflow(self):
        themes = ["RESET_HO_SO", "BUA_AN"]
        result = critic_node(
            {
                "theme": themes,
                "advice_draft": "Hãy ưu tiên rau xanh và ngũ cốc nguyên hạt trong bữa ăn hằng ngày.",
                "evidence": [],
                "patient": {},
            }
        )

        self.assertTrue(result["critique"]["passed"])
        self.assertEqual(result["theme"], [])

        next_node, reason = _decide_next_node(
            {
                "theme": result["theme"],
                "critique": result["critique"],
                "advice_draft": "Hãy ưu tiên rau xanh và ngũ cốc nguyên hạt trong bữa ăn hằng ngày.",
                "trace": ["supervisor", "intake", "supervisor", "advisor", "supervisor", "critic", "supervisor"],
            }
        )
        self.assertEqual((next_node, reason), ("end", "answer_approved"))

        rejected = critic_node(
            {
                "theme": themes,
                "advice_draft": "Thiếu.",
                "evidence": [],
                "patient": {},
            }
        )
        self.assertFalse(rejected["critique"]["passed"])
        self.assertEqual(rejected["theme"], themes)


if __name__ == "__main__":
    unittest.main()
