import os
from pathlib import Path
from typing import Dict, List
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

    # Google LLM
    GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")
    GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

    # Extractor & Nguồn dữ liệu y khoa
    SOURCE_PUBLISHERS: Dict[str, str] = {
        "vinmec.com": "Vinmec",
        "kcb.vn": "Cục Quản lý Khám, chữa bệnh - Bộ Y tế",
        "moh.gov.vn": "Bộ Y tế",
        "tamanhhospital.vn": "Bệnh viện Đa khoa Tâm Anh",
        "bachmai.gov.vn": "Bệnh viện Bạch Mai",
    }

    KB_URL=[
        "https://www.vinmec.com/vie/bai-viet/tieu-chuan-chan-doan-tieu-duong-type-1-vi",
        "https://www.vinmec.com/vie/bai-viet/thuc-don-7-ngay-cho-nguoi-tieu-duong-vi",
        "https://www.vinmec.com/vie/bai-viet/thap-dinh-duong-cho-nguoi-tieu-duong-vi",
        "https://daithaoduong.kcb.vn/upload/files/Pathway-T-_-Ngoc_-2017_08_21_-Approved%20(1).pdf",
        "https://daithaoduong.kcb.vn/dinh-duong-hop-ly-de-phong-benh",
        "https://www.vinmec.com/vie/bai-viet/dau-hieu-som-bao-hieu-benh-tieu-duong-vi",
        "https://bachmai.gov.vn/bai-viet/8-dau-hieu-nhan-biet-ban-bi-tieu-duong?id=a20bc3f7-cef5-48ca-9d23-c4f9403219ed",
        "https://bachmai.gov.vn/bai-viet/dai-thao-duong-nhung-dieu-can-biet?id=732a5703-1f75-91ca-b71b-7e893a3e60bc",
        "https://bachmai.gov.vn/bai-viet/nguoi-tieu-duong-an-gi-khi-om-yeu?id=68206629-b865-44df-05de-4462e4999a4b",
    ]

    CHUNK_MAX_CHARS: int = 500
    WEB_MIN_TEXT_LEN: int = 15
    PDF_MIN_SENT_LEN: int = 25
    PDF_EXCLUDE_KEYWORDS: List[str] = ["liều khởi đầu", "tiêm dưới da", "chống chỉ định thuốc"]
    WEB_SKIP_PHRASES: List[str] = ["đặt lịch khám", "xem thêm:", "bài viết liên quan"]
    DIAGNOSIS_TAG_KEYWORDS: List[str] = [
        "tiêu chuẩn chẩn đoán",
        "chẩn đoán",
        "ngưỡng",
        "mmol/l",
        "mg/dl",
        "hba1c",
        "ogtt",
        "nghiệm pháp",
        "hạ đường huyết",
    ]

    # Knowledge Retriever
    KNOWLEDGE_TOP_K_ROUND_1: int = 12
    KNOWLEDGE_TOP_K_ROUND_2: int = 30
    BMI_OVERWEIGHT_THRESHOLD: float = 25.0

    # Critic (Luật an toàn & Kiểm duyệt trích dẫn)
    GLUCOSE_HYPO_CRITICAL: float = 70.0
    GLUCOSE_HYPER_CRITICAL: float = 250.0
    CRITIC_MIN_DRAFT_LEN: int = 40
    CRITIC_REQUIRE_CITATION: bool = True


settings = Config()