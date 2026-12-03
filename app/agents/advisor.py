import time
from typing import Any, Dict, List, Optional

from app.core.agent_state import AgentState
from app.tools.call_ggai import call_advisor_llm

from app.config import settings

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
    if not llm_enabled:
        raise RuntimeError("Advisor LLM is disabled.")

    critique = state.get("critique")
    rev_rounds = state.get("revision_rounds", 0) + (1 if critique else 0)
    summary = state.get("conversation_summary", "")
    citations: List[Dict[str, str]] = []

    parsed = call_advisor_llm(
        question=state.get("question", ""),
        state=state,
        model_name=model_name,
    )
    candidate = parsed.ans_cho_user.replace("\\n", "\n").strip()
    if parsed.tom_tat:
        summary = parsed.tom_tat.strip()

    valid_urls = {(e.get("url") or "").strip() for e in (state.get("evidence") or [])}
    seen = set()
    for citation in parsed.trich_dan or []:
        item = citation.model_dump()
        url = (item.get("url") or "").strip()
        if url and url in valid_urls and url not in seen:
            seen.add(url)
            citations.append(item)

    if not _is_user_facing_answer(candidate, state, citations):
        raise ValueError("Advisor LLM returned an empty or invalid answer.")

    return {
        "advice_draft": candidate,
        "final_answer": candidate,
        "citations": citations,
        "conversation_summary": summary,
        "critique": None,
        "revision_rounds": rev_rounds,
        "llm_provider": f"gemini:{model_name}",
        "llm_providers": [f"gemini:{model_name}"],
        "llm_calls": 1,
        "trace": ["advisor"],
        "steps": [
            {
                "agent": "Advisor",
                "status": "ok",
                "time_ms": round((time.perf_counter() - t0) * 1000, 2),
            }
        ],
    }