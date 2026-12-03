from functools import partial
import joblib
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import InMemorySaver

from app.config import settings
from app.agents.supervisor import supervisor_node, route_after_supervisor
from app.agents.intake import intake_node
from app.agents.risk import risk_node
from app.agents.knowledge import knowledge_node
from app.agents.advisor import advisor_node
from app.agents.critic import critic_node

from app.core.agent_state import AgentState
from app.tools.neo4j_retriever import Neo4jKnowledgeRetriever


def build_diabetes_graph(llm_enabled: bool = True):
    preprocessor = joblib.load(settings.MODELS_DIR / "pima_preprocessor.sav")
    models = {
        model_id: joblib.load(settings.MODELS_DIR / f"{model_id}.sav")
        for model_id in (
            "decision_tree",
            "random_forest",
            "logistic_regression",
            "knn",
        )
    }
    retriever = Neo4jKnowledgeRetriever(
        uri=settings.NEO4J_URI,
        user=settings.NEO4J_USER,
        password=settings.NEO4J_PASSWORD,
        database=settings.NEO4J_KNOWLEDGE_DATABASE,
    )

    workflow = StateGraph(AgentState)

    # Đổi sang model Gemini thay vì OLLAMA_CHAT_MODEL
    gemini_model = getattr(settings, "GEMINI_MODEL", "gemini-2.5-flash")

    workflow.add_node("supervisor", supervisor_node)
    workflow.add_node(
        "intake",
        partial(
            intake_node,
            llm_enabled=llm_enabled,
            model_name=gemini_model,
        ),
    )
    workflow.add_node("risk", partial(risk_node, preprocessor=preprocessor, models=models))
    workflow.add_node("knowledge", partial(knowledge_node, retriever=retriever))
    workflow.add_node(
        "advisor",
        partial(
            advisor_node,
            llm_enabled=llm_enabled,
            model_name=gemini_model,
        ),
    )
    workflow.add_node("critic", critic_node)

    workflow.set_entry_point("supervisor")

    workflow.add_conditional_edges(
        "supervisor",
        route_after_supervisor,
        {
            "intake": "intake",
            "risk": "risk",
            "knowledge": "knowledge",
            "advisor": "advisor",
            "critic": "critic",
            "end": END,
        },
    )

    for worker in ["intake", "risk", "knowledge", "advisor", "critic"]:
        workflow.add_edge(worker, "supervisor")

    return workflow.compile(checkpointer=InMemorySaver())