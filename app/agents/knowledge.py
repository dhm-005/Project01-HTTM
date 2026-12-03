import time
from typing import Any, Dict, List
from app.config import settings
from app.core.agent_state import AgentState


def _plan_relations_by_rule(state: AgentState) -> List[str]:
    """Lập kế hoạch chọn quan hệ đồ thị dựa trên theme của Intake, chỉ số bệnh nhân & câu hỏi."""
    p = state.get("patient") or {}
    q = state.get("question", "").lower()
    themes = state.get("theme") or []
    relations: List[str] = []

    glucose = float(p["Glucose"]) if p.get("Glucose") is not None else 100.0
    bmi = float(p["BMI"]) if p.get("BMI") is not None else 22.0

    if "DANH_GIA_NGUY_CO" in themes or not themes:
        relations.append("CHUAN_DOAN_CHI_SO")

    if (
        glucose < settings.GLUCOSE_HYPO_CRITICAL
        or glucose > settings.GLUCOSE_HYPER_CRITICAL
        or any(w in q for w in ["cấp cứu", "nguy hiểm", "hạ đường"])
    ):
        relations.append("CANH_BAO_CAP_CUU")

    if (
        "BUA_AN" in themes
        or bmi >= settings.BMI_OVERWEIGHT_THRESHOLD
        or any(w in q for w in ["ăn", "dinh dưỡng", "kiêng", "thực đơn"])
    ):
        relations.append("DINH_DUONG_KIENG_CU")

    if (
        any(t in themes for t in ("VAN_DONG", "THAM_KHAM"))
        or any(w in q for w in ["tập", "vận động", "theo dõi", "tái khám"])
    ):
        relations.append("VAN_DONG_THEO_DOI")

    return list(dict.fromkeys(relations or ["CHUAN_DOAN_CHI_SO"]))


def knowledge_node(state: AgentState, retriever) -> Dict[str, Any]:
    t0 = time.perf_counter()
    rounds = state.get("retrieval_rounds", 0) + 1
    relations = _plan_relations_by_rule(state)

    active_filter = relations if rounds == 1 else None
    top_k = settings.KNOWLEDGE_TOP_K_ROUND_1 if rounds == 1 else settings.KNOWLEDGE_TOP_K_ROUND_2
    search_query = state.get("question", "").strip() or "tiểu đường"

    try:
        res = retriever.search_with_relation_filter(
            query=search_query,
            allowed_relations=active_filter,
            top_k=top_k,
        )
        retrieved_evidence = res.get("evidence") or []
        evidence = retrieved_evidence
        if rounds > 1:
            merged_evidence: Dict[str, Dict[str, Any]] = {}
            for item in (state.get("evidence") or []) + retrieved_evidence:
                key = item.get("chunk_id") or f"{item.get('title', '')}|{item.get('content', '')}"
                merged_evidence.setdefault(key, item)
            evidence = list(merged_evidence.values())[:top_k]

        graph_edges = res.get("graph_edges") or []
        needs_more_evidence = rounds == 1 and len(evidence) >= top_k

        return {
            "evidence": evidence,
            "knowledge_strategy": {
                "allowed_relations": active_filter or [],
                "graph_edges": graph_edges,
                "round": rounds,
                "top_k": top_k,
                "result_count": len(evidence),
            },
            "retrieval_rounds": rounds,
            "needs_more_evidence": needs_more_evidence,
            "retrieval_failed": False,
            "trace": ["knowledge"],
            "steps": [
                {
                    "agent": "Knowledge",
                    "status": "ok" if evidence else "empty",
                    "time_ms": round((time.perf_counter() - t0) * 1000, 2),
                }
            ],
        }
    except Exception as exc:
        evidence = state.get("evidence") or []
        previous_strategy = state.get("knowledge_strategy") or {}
        return {
            "evidence": evidence,
            "knowledge_strategy": {
                **previous_strategy,
                "round": rounds,
                "top_k": top_k,
                "result_count": len(evidence),
            },
            "retrieval_rounds": rounds,
            "retrieval_failed": True,
            "needs_more_evidence": False,
            "errors": [f"Knowledge retrieval fallback: {exc}"],
            "trace": ["knowledge"],
            "steps": [
                {
                    "agent": "Knowledge",
                    "status": "fallback",
                    "time_ms": round((time.perf_counter() - t0) * 1000, 2),
                }
            ],
        }