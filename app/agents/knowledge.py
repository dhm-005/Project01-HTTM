import time
from typing import Dict, Any, List
from app.core.agent_state import AgentState


def _plan_relations_by_rule(state: AgentState) -> List[str]:
    """Lập kế hoạch chọn quan hệ đồ thị dựa trên chỉ số bệnh nhân & câu hỏi"""
    p = state.get("patient") or {}
    q = state.get("question", "").lower()
    relations = ["CHUAN_DOAN_CHI_SO"]

    glucose = float(p.get("Glucose", 100))
    bmi = float(p.get("BMI", 22))

    if glucose < 70 or glucose > 250 or any(w in q for w in ["cấp cứu", "nguy hiểm", "hạ đường"]):
        relations.append("CANH_BAO_CAP_CUU")
    if bmi >= 25 or any(w in q for w in ["ăn", "dinh dưỡng", "kiêng", "thực đơn"]):
        relations.append("DINH_DUONG_KIENG_CU")
    if any(w in q for w in ["tập", "vận động", "theo dõi", "tái khám"]):
        relations.append("VAN_DONG_THEO_DOI")

    return list(dict.fromkeys(relations))


def knowledge_node(state: AgentState, retriever) -> Dict[str, Any]:
    t0 = time.perf_counter()
    rounds = state.get("retrieval_rounds", 0) + 1
    relations = _plan_relations_by_rule(state)

    active_filter = relations if rounds == 1 else None
    top_k = 3 if rounds == 1 else 5
    search_query = f"{state.get('question', '')} đái tháo đường dinh dưỡng vận động theo dõi".strip()

    try:
        res = retriever.search_with_relation_filter(
            query=search_query,
            allowed_relations=active_filter,
            top_k=top_k,
        )
        evidence = res.get("evidence") or []
        graph_edges = res.get("graph_edges") or []

        return {
            "evidence": evidence,
            "knowledge_strategy": {
                "allowed_relations": active_filter or [],
                "graph_edges": graph_edges,
            },
            "retrieval_rounds": rounds,
            "needs_more_evidence": False,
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
        return {
            "evidence": [],
            "knowledge_strategy": {"allowed_relations": [], "graph_edges": []},
            "retrieval_rounds": rounds,
            "retrieval_failed": True,
            "needs_more_evidence": False,
            "errors": [f"Knowledge retrieval fallback: {exc}"],
            "trace": ["knowledge"],
            "steps": [{"agent": "Knowledge", "status": "fallback", "time_ms": round((time.perf_counter() - t0) * 1000, 2)}],
        }