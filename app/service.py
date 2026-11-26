import threading
from app.core.workflow import build_diabetes_graph

DISCLAIMER = (
    "\n\n---\n*Khuyến cáo miễn trừ trách nhiệm: Thông tin trên được tổng hợp từ mô hình học máy "
    "và tài liệu y khoa (Vinmec, Bộ Y tế) chỉ mang tính chất tham khảo hỗ trợ, không thay thế "
    "chẩn đoán hay chỉ định điều trị của bác sĩ chuyên khoa.*"
)

def format_response(state: dict) -> dict:
    # Ưu tiên final_answer (sau Critic), nếu chưa có thì lấy advice_draft từ Advisor
    body = (state.get("final_answer") or state.get("advice_draft") or "").strip()

    # Phòng vệ cuối cùng: nếu cả 2 đều rỗng, tự ghép kết quả Risk + Evidence để không bao giờ hiện bong bóng trống
    if not body:
        risk = state.get("risk") or {}
        ev = state.get("evidence") or []
        parts = []
        if risk:
            parts.append(
                f"Đánh giá nguy cơ ({risk.get('model_label', 'ML')}): "
                f"Nhóm '{risk.get('risk_group')}' (xác suất {risk.get('probability', 0)*100:.1f}%)."
            )
        if ev:
            parts.append("Khuyến nghị tham khảo: " + " ".join(e.get("content", "") for e in ev[:2]))
        body = "\n".join(parts)

    disclaimer = DISCLAIMER
    full_answer = f"{body}\n\n{disclaimer}" if body else disclaimer

    return {
        "answer": full_answer,
        "advice_draft": body,
        "patient": state.get("patient") or {},
        "risk": state.get("risk") or {},
        "evidence": state.get("evidence") or [],
    }

_graph = None
_graph_lock = threading.Lock()

def get_graph():
    global _graph
    if _graph is None:
        with _graph_lock:
            if _graph is None:
                _graph = build_diabetes_graph()
    return _graph