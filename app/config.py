import os
from pathlib import Path
from dotenv import load_dotenv

# config.py nằm trong Project01-HTTM/app/config.py -> parents[1] là Project01-HTTM/
PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")


class Config:
    PROJECT_ROOT: Path = PROJECT_ROOT
    MODELS_DIR: Path = PROJECT_ROOT / "models"
    WEB_DIR: Path = PROJECT_ROOT / "web"
    DATABASE_DIR: Path = PROJECT_ROOT / "database"

    # Server FastAPI
    APP_HOST: str = os.getenv("APP_HOST", "127.0.0.1")
    APP_PORT: int = int(os.getenv("APP_PORT", "8000"))

    # Neo4j Knowledge Graph
    NEO4J_URI: str = os.getenv("NEO4J_URI", "bolt://localhost:7687")
    NEO4J_USER: str = os.getenv("NEO4J_USER", "neo4j")
    NEO4J_PASSWORD: str = os.getenv("NEO4J_PASSWORD", "")
    NEO4J_KNOWLEDGE_DATABASE: str = os.getenv("NEO4J_KNOWLEDGE_DATABASE", "ykhoa")

    # Ollama LLM
    OLLAMA_CHAT_MODEL: str = os.getenv("OLLAMA_CHAT_MODEL", "qwen3:4b")


settings = Config()