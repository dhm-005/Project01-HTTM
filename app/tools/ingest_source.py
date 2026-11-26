import re
import unicodedata
from io import BytesIO
from typing import Dict, List
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup
from pypdf import PdfReader


def _slugify(text: str) -> str:
    """Chuyển tiêu đề tiếng Việt thành chuỗi ID không dấu (vd: 'Ngày 1' -> 'ngay_1')"""
    text = unicodedata.normalize("NFD", text.casefold())
    text = "".join(c for c in text.translate(str.maketrans({"đ": "d"})) if unicodedata.category(c) != "Mn")
    text = re.sub(r"[^a-z0-9]+", "_", text).strip("_")
    return text[:40] or "section"


def _classify_tag(title: str, content: str) -> str:
    """Gắn đúng 1 trong 2 nhãn: 'chẩn đoán chỉ số' hoặc 'lời khuyên'"""
    text = f"{title} {content}".lower()
    if any(
        w in text
        for w in [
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
    ):
        return "chẩn đoán chỉ số"
    return "lời khuyên"

def _detect_publisher(url: str) -> str:
    netloc = urlparse(url).netloc.lower()
    if "vinmec" in netloc:
        return "Vinmec"
    if "kcb.vn" in netloc:
        return "Cục Quản lý Khám, chữa bệnh - Bộ Y tế"
    return netloc.removeprefix("www.")


def extract_from_web(src_id: str, url: str) -> List[Dict[str, str]]:
    """Tách bài viết web thành các chunk theo từng thẻ tiêu đề (h2, h3)"""
    headers = {"User-Agent": "Mozilla/5.0"}
    resp = requests.get(url, headers=headers, timeout=20)
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")
    publisher = _detect_publisher(url)

    sections = []
    current_title = "Tổng quan"
    current_lines = []

    def _add_web_section(title: str, lines: List[str]):
        content = " ".join(lines)
        sections.append({
            "type": "web",
            "src_id": src_id,
            "chunk_id": f"{src_id}__{_slugify(title)}",
            "url": url,
            "title": title,
            "publisher": publisher,
            "tag": _classify_tag(title, content),  # "chẩn đoán chỉ số" hoặc "lời khuyên"
            "content": content,
        })

    for tag in soup.find_all(["h2", "h3", "p", "li"]):
        text = re.sub(r"\s+", " ", tag.get_text(" ", strip=True)).strip()
        if not text or len(text) < 15:
            continue

        if tag.name in ("h2", "h3"):
            if current_lines:
                _add_web_section(current_title, current_lines)
                current_lines = []
            current_title = text
        else:
            if any(skip in text.lower() for skip in [
                "đặt lịch khám", "xem thêm:", "bài viết liên quan"
            ]):
                continue
            current_lines.append(text)

    if current_lines:
        _add_web_section(current_title, current_lines)

    return sections


def _chunk_long_text(text: str, max_chars: int = 500) -> List[str]:
    """Cắt nhỏ thêm nếu một đầu mục PDF quá dài (>500 ký tự) theo ranh giới câu."""
    sentences = re.split(r"(?<=[.!?])\s+", text)
    chunks, current = [], ""
    for sent in sentences:
        sent = sent.strip()
        if not sent or len(sent) < 25:
            continue
        if len(current) + len(sent) + 1 <= max_chars:
            current = f"{current} {sent}".strip()
        else:
            if current:
                chunks.append(current)
            current = sent
    if current:
        chunks.append(current)
    return chunks


def extract_from_pdf(src_id: str, url: str) -> List[Dict[str, str]]:
    """Tải PDF từ URL, tách theo đầu mục, gắn tag 1 trong 2 loại & cắt chunk."""
    headers = {"User-Agent": "Mozilla/5.0"}
    resp = requests.get(url, headers=headers, timeout=30)
    resp.raise_for_status()

    reader = PdfReader(BytesIO(resp.content))
    publisher = _detect_publisher(url)

    heading_pattern = re.compile(
        r"^(?:[IVX]+\.|(?:\d+\.)+\d*)\s+[A-ZÀÁÂÃÈÉÊÌÍÒÓÔÕÙÚĂĐĨŨƠƯẠ-Ỹ].{3,80}$"
    )

    sections: List[Dict[str, str]] = []
    current_title = "Tổng quan hướng dẫn"
    current_lines: List[str] = []

    def _flush_section(title: str, lines: List[str]):
        full_text = re.sub(r"\s+", " ", " ".join(lines)).strip()
        if not full_text:
            return
        if any(w in full_text.lower() for w in ["liều khởi đầu", "tiêm dưới da", "chống chỉ định thuốc"]):
            return

        sub_chunks = _chunk_long_text(full_text, max_chars=500)
        base_slug = _slugify(title)
        for idx, chunk_text in enumerate(sub_chunks):
            suffix = f"_{idx + 1}" if len(sub_chunks) > 1 else ""
            sections.append({
                "type": "pdf",
                "src_id": src_id,
                "chunk_id": f"{src_id}__{base_slug}{suffix}",
                "url": url,
                "title": title,
                "publisher": publisher,
                "tag": _classify_tag(title, chunk_text),  # "chẩn đoán chỉ số" hoặc "lời khuyên"
                "content": chunk_text,
            })

    for page in reader.pages:
        raw_page = page.extract_text() or ""
        for raw_line in raw_page.splitlines():
            line = re.sub(r"\s+", " ", raw_line).strip()
            if not line or line.isdigit():
                continue

            if heading_pattern.match(line):
                _flush_section(current_title, current_lines)
                current_title = line
                current_lines = []
            else:
                current_lines.append(line)

    _flush_section(current_title, current_lines)
    return sections


def extract_info(src_id: str, url: str) -> List[Dict[str, str]]:
    if url.lower().split("?")[0].endswith(".pdf"):
        return extract_from_pdf(src_id, url)
    return extract_from_web(src_id, url)