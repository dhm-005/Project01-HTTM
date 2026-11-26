import json
import logging
import re
import time
import ollama
from typing import Dict, Any
from app.core.agent_state import AgentState

logger = logging.getLogger(__name__)


def _template_fallback(state: AgentState) -> str:
    """Mẫu câu dự phòng có cấu trúc khi dịch vụ LLM tắt hoặc lỗi"""
    p = state.get("patient") or {}
    r = state.get("risk") or {}
    ev = state.get("evidence") or []
    question = (state.get("question") or "").casefold()
    fasting_context_supplied = any(
        phrase in question for phrase in ("lúc đói", "nhịn ăn", "fasting", "fasted")
    )
    if not fasting_context_supplied:
        ev = [
            item
            for item in ev
            if not any(
                phrase in f"{item.get('title', '')} {item.get('content', '')}".casefold()
                for phrase in ("chẩn đoán", "đường huyết lúc đói", "tiền tiểu đường")
            )
        ]

    lines = []
    g = float(p.get("Glucose", 100))
    if g < 70:
        lines.append("CẢNH BÁO KHẨN CẤP: Chỉ số đường huyết < 70 mg/dL (hạ đường huyết), cần bổ sung ngay 15g đường nhanh và liên hệ cơ sở y tế.")
    elif g > 250:
        lines.append("CẢNH BÁO KHẨN CẤP: Chỉ số đường huyết > 250 mg/dL (nguy cơ tăng đường huyết cấp), cần đến cơ sở y tế kiểm tra ngay.")

    if r:
        impacts = ", ".join([f"{k} ({v:+.2f})" for k, v in list(r.get("feature_impacts", {}).items())[:3]])
        lines.append(
            f"1. Đánh giá nguy cơ ({r.get('model_label', 'Decision Tree')}): "
            f"Nhóm '{r.get('risk_group')}' với xác suất dương tính {r.get('probability', 0)*100:.1f}%. "
            f"Yếu tố ảnh hưởng chính: {impacts}."
        )

    if ev:
        lines.append("2. Bằng chứng & Khuyến nghị y khoa:")
        for item in ev:
            lines.append(f"- [{item['source']}]: {item['content']}")
    else:
        lines.append(
            "2. Không tìm thấy tài liệu y khoa phù hợp để hỗ trợ khuyến nghị cụ thể. "
            "Vui lòng trao đổi với nhân viên y tế."
        )

    return "\n".join(lines)

def _is_user_facing_answer(draft: str, state: AgentState) -> bool:
    cleaned = draft.strip()
    lowered = cleaned.casefold()

    # Chấp nhận cả dạng thường lẫn in đậm Markdown (**Đánh giá nguy cơ:**)
    if not re.match(r"^(?:[\-\*\d\.\s]*)?\*{0,2}đánh giá nguy cơ\s*:", lowered):
        logger.warning("Advisor reject reason: missing 'Đánh giá nguy cơ:' prefix | output=%r", cleaned)
        return False

    if not re.search(r"\n\s*(?:[\-\*\d\.\s]*)?\*{0,2}khuyến nghị\s*:", lowered):
        logger.warning("Advisor reject reason: missing 'Khuyến nghị:' section | output=%r", cleaned)
        return False

    if len(cleaned.split()) > 160:
        logger.warning("Advisor reject reason: too long (%d words)", len(cleaned.split()))
        return False

    if re.search(r"\b(?:okay,|first,|the user|i need to|let's|wait, but)\b|<think>", lowered):
        logger.warning("Advisor reject reason: leaked English/reasoning tokens")
        return False

    question = (state.get("question") or "").casefold()
    fasting_context_supplied = any(
        phrase in question for phrase in ("lúc đói", "nhịn ăn", "fasting", "fasted")
    )
    if not fasting_context_supplied and any(
        phrase in lowered
        for phrase in ("được chẩn đoán", "ngưỡng 126", "tiêu chuẩn chẩn đoán")
    ):
        logger.warning("Advisor reject reason: diagnostic threshold without fasting context")
        return False

    return True


def advisor_node(state: AgentState, llm_enabled: bool = True, model_name: str = "qwen3:4b") -> Dict[str, Any]:
    t0 = time.perf_counter()
    critique = state.get("critique")
    rev_rounds = state.get("revision_rounds", 0) + (1 if critique else 0)

    if not llm_enabled:
        draft = _template_fallback(state)
        provider = "template_fallback"
    else:
        try:
            ev_block = "\n".join([f"- [{e['source']}] ({e['url']}): {e['content']}" for e in state.get("evidence", [])])
            critique_note = f"\nLỖI CẦN SỬA TỪ CRITIC: {critique.get('errors')}" if critique else ""
            prompt = (
                "Bạn là trợ lý sàng lọc nguy cơ đái tháo đường tiếng Việt "
                "(tuyệt đối không dùng từ tiếng Anh). "
                "Lưu ý ý nghĩa chỉ số Pima: "
                "Glucose là đường huyết (mg/dL), BloodPressure là huyết áp tâm trương (mmHg,"
                "bình thường 60-80 mmHg, >80 là cao nhẹ chứ không phải huyết áp thấp), "
                "BMI là chỉ số khối cơ thể.\n"
                "Trả về JSON gồm đúng 2 trường:\n"
                "- 'danh_gia_nguy_co': Nêu rõ nhóm nguy cơ, xác suất từ "
                "kết quả mô hình và các chỉ số nổi bật của người dùng (tối đa 45 từ).\n"
                "- 'khuyen_nghi': Tổng hợp lời khuyên thực tế (ăn uống, vận động, theo dõi sức khỏe, thăm khám bác sĩ) "
                "dựa trực tiếp vào Bằng chứng y khoa bên dưới, "
                "kèm trích dẫn nguồn trong ngoặc đơn ví dụ "
                "(Nguồn: Vinmec) hoặc (Nguồn: Bộ Y tế). "
                "Không tự suy đoán y khoa ngoài bằng chứng (tối đa 75 từ).\n"
                f"Hồ sơ bệnh nhân: {state.get('patient')}\n"
                f"Kết quả mô hình dự đoán: {state.get('risk')}\n"
                f"Bằng chứng y khoa từ Neo4j:\n{ev_block}\n"
                f"Câu hỏi người dùng: {state.get('question')}{critique_note}"
            )
            response_schema = {
                "type": "object",
                "properties": {
                    "danh_gia_nguy_co": {
                        "type": "string",
                        "description": ("Tóm tắt mức nguy cơ và xác suất từ "
                        "mô hình (tối đa 45 từ, tiếng Việt)."),
                    },
                    "khuyen_nghi": {
                        "type": "string",
                        "description": ("Lời khuyên theo dõi/dinh dưỡng/vận động dựa "
                        "trên bằng chứng và trích dẫn nguồn (tối đa 65 từ, tiếng Việt)."),
                    },
                },
                "required": ["danh_gia_nguy_co", "khuyen_nghi"],
                "additionalProperties": False,
            }
            resp = ollama.chat(
                model=model_name,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Chỉ trả về JSON hợp lệ gồm 2 trường 'danh_gia_nguy_co' và 'khuyen_nghi' "
                            "bằng tiếng Việt thuần túy. Không chẩn đoán bệnh, "
                            "không tự bịa khuyến nghị ngoài bằng chứng."
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
                think=False,
                format=response_schema,
                options={"num_predict": 320},
            )
            parsed = json.loads(resp["message"]["content"])
            dg = (parsed.get("danh_gia_nguy_co") or "").strip().removeprefix("Đánh giá nguy cơ:").strip()
            kn = (parsed.get("khuyen_nghi") or "").strip().removeprefix("Khuyến nghị:").strip()
            candidate = f"Đánh giá nguy cơ: {dg}\nKhuyến nghị: {kn}" if (dg and kn) else ""
            
            if _is_user_facing_answer(candidate, state):
                draft = candidate
                provider = f"ollama:{model_name}"
            else:
                logger.warning(
                    "Advisor rejected non-user-facing LLM output; " \
                    "using template fallback.")
                draft = _template_fallback(state)
                provider = "template_fallback"
        except Exception:
            logger.exception(
                "Advisor LLM request failed; " \
                "using template fallback.")
            draft = _template_fallback(state)
            provider = "template_fallback"

    if not draft or not draft.strip():
        draft = _template_fallback(state)
        provider = "template_fallback"

    return {
        "advice_draft": draft,
        "critique": None,
        "revision_rounds": rev_rounds,
        "llm_provider": provider,
        "llm_providers": [provider],
        "llm_calls": 0 if provider == "template_fallback" else 1,
        "trace": ["advisor"],
        "steps": [{
            "agent": "Advisor", "status": "ok", 
            "time_ms": round((time.perf_counter()-t0)*1000, 2)
        }]
    }