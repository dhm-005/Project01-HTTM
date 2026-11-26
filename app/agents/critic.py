import time
from typing import Dict, Any
from app.core.agent_state import AgentState

def critic_node(state: AgentState) -> Dict[str, Any]:
    """Kiểm tra 2 lớp: Luật an toàn y khoa cứng + Đối chiếu trích dẫn"""
    t0 = time.perf_counter()
    p = state.get("patient") or {}
    draft = state.get("advice_draft", "")
    ev = state.get("evidence") or []
    errors = []

    # 1. Luật an toàn ngưỡng đường huyết nguy hiểm
    glucose = float(p.get("Glucose", 100))
    if (glucose < 70 or glucose > 250) and "cảnh báo" not in draft.lower():
        errors.append("Thiếu cảnh báo an toàn y " \
        "khoa khẩn cấp cho ngưỡng " \
        "đường huyết nguy hiểm (<70 hoặc >250 mg/dL).")

    # 2. Luật bắt buộc trích dẫn nguồn khi có bằng chứng
    if ev and ("vinmec" not in draft.lower() 
               and "bộ y tế" not in draft.lower()):
        errors.append("Câu trả lời chưa trích dẫn " \
        "nguồn từ Vinmec hoặc Bộ Y tế.")

    # 3. Kiểm tra độ dài tối thiểu tránh câu trả lời rỗng
    if len(draft.strip()) < 40:
        errors.append("Nội dung tư vấn quá ngắn, thiếu chi tiết lâm sàng.")

    passed = len(errors) == 0
    return {
        "critique": {
            "passed": passed,
            "has_priority_error": not passed,
            "errors": errors
        },
        "trace": ["critic"],
        "steps": [
            {"agent": "Critic", 
             "status": "pass" if passed else "reject", 
             "time_ms": round((time.perf_counter()-t0)*1000, 2)
            }
        ]
    }