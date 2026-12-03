import logging
import time
from typing import Any, Dict

from app.core.agent_state import AgentState

logger = logging.getLogger(__name__)

WORKER_NODES = {"intake", "risk", "knowledge", "advisor", "critic"}


def supervisor_node(state: AgentState) -> Dict[str, Any]:
    started = time.perf_counter()
    return {
        "trace": ["supervisor"],
        "steps": [
            {
                "agent": "Supervisor",
                "status": "routing",
                "time_ms": round((time.perf_counter() - started) * 1000, 2),
            }
        ],
    }


def _decide_next_node(state: AgentState) -> str:
    trace = state.get("trace") or []

    # 1. Chống lặp vô hạn trong cùng 1 lượt hỏi
    last_intake_idx = max((i for i, node in enumerate(trace) if node == "intake"), default=0)
    if len(trace) - last_intake_idx >= 15:
        return "end"

    # 2. Luôn chạy Intake đầu tiên ở mỗi lượt hỏi mới để bóc tách chỉ số & phân loại chủ đề
    # (Khi bắt đầu lượt mới, node liền trước 'supervisor' hiện tại không phải là worker node)
    prev_node = trace[-2] if len(trace) >= 2 else None
    if prev_node not in WORKER_NODES:
        return "intake"

    themes = state.get("theme") or []

    # 3. Nếu Intake báo thiếu thông tin / không rõ câu hỏi -> dừng lại trả lời user
    if "KHONG_DU_THONG_TIN" in themes or state.get("awaiting_input"):
        return "end"

    # 4. Nhánh có yêu cầu ĐÁNH GIÁ NGUY CƠ -> bắt buộc đủ chỉ số và chạy Risk
    if "DANH_GIA_NGUY_CO" in themes:
        if not state.get("patient_complete"):
            return "end"  # Intake đã soạn câu nhắc bổ sung chỉ số trong final_answer / ans_cho_user
        if not state.get("risk"):
            return "risk"

    # 5. Các chủ đề khác (BUA_AN, VAN_DONG, THAM_KHAM) hoặc sau khi đã có Risk -> gọi Knowledge (Neo4j)
    if not state.get("retrieval_rounds") or state.get("needs_more_evidence"):
        return "knowledge"

    # 6. Vòng lặp kiểm duyệt Critic <-> Advisor
    critique = state.get("critique")
    if critique is not None:
        if critique.get("passed") or state.get("revision_rounds", 0) >= 2:
            return "end"
        return "advisor"

    if state.get("advice_draft"):
        return "critic"

    return "advisor"


def route_after_supervisor(state: AgentState) -> str:
    next_node = _decide_next_node(state)
    logger.info(
        "[ROUTE] -> %-9s | themes=%s | complete=%s | risk=%s | retrieval=%s | draft=%s | critique_passed=%s | rev=%s",
        next_node.upper(),
        state.get("theme", []),
        state.get("patient_complete"),
        bool(state.get("risk")),
        state.get("retrieval_rounds", 0),
        bool(state.get("advice_draft")),
        state.get("critique", {}).get("passed") if state.get("critique") else None,
        state.get("revision_rounds", 0),
    )
    return next_node