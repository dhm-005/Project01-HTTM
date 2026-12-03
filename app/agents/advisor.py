import logging
import time
from typing import Any, Dict, List, Optional

from app.core.agent_state import AgentState
from app.tools.call_ggai import call_advisor_llm

from app.config import settings

logger = logging.getLogger(__name__)


def _template_fallback(state: AgentState) -> str:
    """Mẫu câu dự phòng có cấu trúc khi dịch vụ LLM tắt hoặc lỗi."""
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
    if p.get("Glucose") is not None:
        g = float(p["Glucose"])
        if g < 70:
            lines.append("CẢNH BÁO KHẨN CẤP: Chỉ số đường huyết < 70 mg/dL (hạ đường huyết), cần bổ sung ngay 15g đường nhanh và liên hệ cơ sở y tế.")
        elif g > 250:
            lines.append("CẢNH BÁO KHẨN CẤP: Chỉ số đường huyết > 250 mg/dL (nguy cơ tăng đường huyết cấp), cần đến cơ sở y tế kiểm tra ngay.")

    if r:
        impacts = ", ".join([f"{k} ({v:+.2f})" for k, v in list(r.get("feature_impacts", {}).items())[:3]])
        lines.append(
            f"Đánh giá nguy cơ ({r.get('model_label', 'Decision Tree')}): "
            f"Nhóm '{r.get('risk_group')}' với xác suất dương tính {r.get('probability', 0)*100:.1f}%. "
            f"Yếu tố ảnh hưởng chính: {impacts}."
        )

    if ev:
        lines.append("Khuyến nghị y khoa:")
        for item in ev:
            lines.append(f"- [{item['source']}]: {item['content']}")
    else:
        lines.append(
            "Không tìm thấy tài liệu y khoa phù hợp để hỗ trợ khuyến nghị cụ thể. "
            "Vui lòng trao đổi với nhân viên y tế."
        )

    return "\n".join(lines)

def _is_user_facing_answer(text: str, state: AgentState, citations: Optional[List[Any]] = None) -> bool:
    if not text or len(text.strip()) < 20:
        return False
    # Kiểm tra nguồn qua mảng citations mới hoặc text cũ
    if state.get("evidence"):
        has_citation_obj = bool(citations and len(citations) > 0)
        has_citation_text = ("nguồn" in text.casefold()) or ("vinmec" in text.casefold()) or ("bộ y tế" in text.casefold())
        if not (has_citation_obj or has_citation_text):
            return False
    return True

def advisor_node(
    state: AgentState,
    llm_enabled: bool = True,
    model_name: str = settings.GEMINI_MODEL,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    critique = state.get("critique")
    rev_rounds = state.get("revision_rounds", 0) + (1 if critique else 0)
    summary = state.get("conversation_summary", "")
    citations: List[Dict[str, str]] = []

    if not llm_enabled:
        draft = _template_fallback(state)
        provider = "template_fallback"
    else:
        try:
            parsed = call_advisor_llm(
                question=state.get("question", ""),
                state=state,
                model_name=model_name,
            )
            candidate = (parsed.ans_cho_user or "").replace("\\n", "\n").strip()
            if parsed.tom_tat:
                summary = parsed.tom_tat.strip()

            # Lọc URL hợp lệ đối chiếu từ evidence để chống LLM bịa link
            valid_urls = {(e.get("url") or "").strip() for e in (state.get("evidence") or [])}
            seen = set()
            for c in (parsed.trich_dan or []):
                item = c.model_dump()
                url = (item.get("url") or "").strip()
                if url and url in valid_urls and url not in seen:
                    seen.add(url)
                    citations.append(item)

            if _is_user_facing_answer(candidate, state, parsed.trich_dan):
                draft = candidate
                provider = f"gemini:{model_name}"
            else:
                draft = _template_fallback(state)
                provider = "template_fallback"
        except Exception:
            logger.exception("Advisor Gemini LLM request failed; using template fallback.")
            draft = _template_fallback(state)
            provider = "template_fallback"

    if not draft or not draft.strip():
        draft = _template_fallback(state)
        provider = "template_fallback"

    return {
        "advice_draft": draft,
        "final_answer": draft,
        "citations": citations,
        "conversation_summary": summary,
        "critique": None,
        "revision_rounds": rev_rounds,
        "llm_provider": provider,
        "llm_providers": [provider],
        "llm_calls": 0 if provider == "template_fallback" else 1,
        "trace": ["advisor"],
        "steps": [
            {
                "agent": "Advisor",
                "status": "ok",
                "time_ms": round((time.perf_counter() - t0) * 1000, 2),
            }
        ],
    }