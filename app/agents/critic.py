import time
from typing import Any, Dict
from app.config import settings
from app.core.agent_state import AgentState


def critic_node(state: AgentState) -> Dict[str, Any]:
    """Kiểm tra 2 lớp: Luật an toàn y khoa cứng + Đối chiếu trích dẫn động theo nguồn."""
    t0 = time.perf_counter()
    p = state.get("patient") or {}
    draft = state.get("advice_draft", "")
    draft_lower = draft.casefold()
    ev = state.get("evidence") or []
    errors = []

    # 1. Luật an toàn ngưỡng đường huyết nguy hiểm (chỉ kiểm tra khi hồ sơ có Glucose)
    if p.get("Glucose") is not None:
        glucose = float(p["Glucose"])
        if (
            (glucose < settings.GLUCOSE_HYPO_CRITICAL or glucose > settings.GLUCOSE_HYPER_CRITICAL)
            and "cảnh báo" not in draft_lower
        ):
            errors.append(
                f"Thiếu cảnh báo an toàn y khoa khẩn cấp cho ngưỡng đường huyết nguy hiểm "
                f"(<{settings.GLUCOSE_HYPO_CRITICAL:g} hoặc >{settings.GLUCOSE_HYPER_CRITICAL:g} mg/dL)."
            )

    # 2. Luật bắt buộc trích dẫn nguồn khi có bằng chứng (tự động nhận diện mọi nguồn mới)
    if settings.CRITIC_REQUIRE_CITATION and ev:
        has_citations = bool(state.get("citations")) or ("nguồn" in draft.casefold())
        if settings.CRITIC_REQUIRE_CITATION and state.get("evidence") and not has_citations:
            errors.append("Thiếu trích dẫn nguồn y khoa.")

    # 3. Kiểm tra độ dài tối thiểu tránh câu trả lời rỗng/cụt
    if len(draft.strip()) < settings.CRITIC_MIN_DRAFT_LEN:
        errors.append("Nội dung tư vấn quá ngắn, thiếu chi tiết lâm sàng.")

    passed = len(errors) == 0
    return {
        "critique": {
            "passed": passed,
            "has_priority_error": not passed,
            "errors": errors,
        },
        "theme": [] if passed else state.get("theme", []),
        "trace": ["critic"],
        "steps": [
            {
                "agent": "Critic",
                "status": "pass" if passed else "reject",
                "time_ms": round((time.perf_counter() - t0) * 1000, 2),
            }
        ],
    }