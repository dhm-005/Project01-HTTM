import json
import logging
import os
from pathlib import Path
from typing import Dict, Iterator, Literal, Optional
from uuid import uuid4

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from langchain_core.runnables import RunnableConfig
from langgraph.types import Command
from pydantic import BaseModel, Field

from app.service import format_response, get_graph

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Pima Diabetes Risk")

WEB_DIR = PROJECT_ROOT / "web"
if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    model_id: Literal[
        "decision_tree",
        "random_forest",
        "logistic_regression",
        "knn",
    ] = "decision_tree"
    thread_id: Optional[str] = None
    resume_data: Optional[Dict[str, float]] = None


def _sse(event: str, **payload: object) -> str:
    data = json.dumps({"event": event, **payload}, ensure_ascii=False, default=str)
    return f"data: {data}\n\n"


@app.get("/")
def home() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


@app.post("/chat")
def chat_stream(request: ChatRequest) -> StreamingResponse:
    if request.resume_data is not None and not request.thread_id:
        raise HTTPException(status_code=400, detail="thread_id is required to resume a chat")
    thread_id = request.thread_id or str(uuid4())
    config: RunnableConfig = {"configurable": {"thread_id": thread_id}}

    def events() -> Iterator[str]:
        yield _sse("start", thread_id=thread_id)
        try:
            graph = get_graph()
            existing_snapshot = graph.get_state(config)
            saved_patient = dict((existing_snapshot.values or {}).get("patient") or {})

            for task in existing_snapshot.tasks:
                for intr in task.interrupts:
                    intr_val = getattr(intr, "value", {}) or {}
                    if isinstance(intr_val, dict) and intr_val.get("current_patient"):
                        saved_patient.update(intr_val["current_patient"])

            if request.resume_data is not None:
                graph_input = Command(resume=request.resume_data)
            else:
                graph_input = {
                    "question": request.question,
                    "model_id": request.model_id,
                    "patient": saved_patient,
                    "patient_complete": False,
                    "risk": {},
                    "evidence": [],
                    "needs_more_evidence": False,
                    "advice_draft": "",
                    "final_answer": "",
                    "critique": None,
                    "revision_rounds": 0,
                    "retrieval_rounds": 0,
                }

            for update in graph.stream(graph_input, config, stream_mode="updates"):
                if not isinstance(update, dict):
                    continue
                for node, node_update in update.items():
                    if node != "__interrupt__":
                        step_details = {}
                        if node == "knowledge" and isinstance(node_update, dict):
                            strategy = node_update.get("knowledge_strategy") or {}
                            if strategy.get("round") is not None:
                                step_details["round"] = strategy["round"]
                        yield _sse("step", node=node, **step_details)

            snapshot = graph.get_state(config)
            interrupts = [
                interrupt
                for task in snapshot.tasks
                for interrupt in task.interrupts
            ]
            if interrupts:
                details = getattr(interrupts[0], "value", {})
                yield _sse("interrupt", thread_id=thread_id, details=details)
                return

            formatted = format_response(snapshot.values)
            yield _sse("done", state=snapshot.values, result=formatted)
        except Exception as exc:
            logger.exception("Chat request failed for thread %s", thread_id)
            yield _sse("error", message=str(exc), thread_id=thread_id)

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


if __name__ == "__main__":
    uvicorn.run(
        "app.main:app",
        host=os.getenv("APP_HOST", "127.0.0.1"),
        port=int(os.getenv("APP_PORT", "8000")),
        reload=True,
    )