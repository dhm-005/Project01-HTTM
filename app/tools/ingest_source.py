import hashlib
import re
import unicodedata
from io import BytesIO
from typing import Callable, Dict, List
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup
from pypdf import PdfReader
from app.config import settings


def _slugify(text: str) -> str:
    text = unicodedata.normalize("NFD", text.casefold())
    text = "".join(c for c in text.translate(str.maketrans({"đ": "d"})) if unicodedata.category(c) != "Mn")
    text = re.sub(r"[^a-z0-9]+", "_", text).strip("_")
    return text[:40] or "section"


def _chunk_id(src_id: str, title: str, chunk_text: str, index: int, chunk_count: int) -> str:
    digest = hashlib.sha256(chunk_text.encode("utf-8")).hexdigest()[:10]
    suffix = f"_{index + 1}" if chunk_count > 1 else ""
    return f"{src_id}__{_slugify(title)}{suffix}_{digest}"


def _classify_tag(title: str, content: str) -> str:
    text = f"{title} {content}".lower()
    if any(w in text for w in settings.DIAGNOSIS_TAG_KEYWORDS):
        return "chẩn đoán chỉ số"
    return "lời khuyên"


def _detect_publisher(url: str) -> str:
    netloc = urlparse(url).netloc.lower().removeprefix("www.")
    for domain, label in settings.SOURCE_PUBLISHERS.items():
        if domain in netloc:
            return label
    return netloc.split(".")[0].capitalize() if netloc else "Tài liệu y khoa"


def _chunk_long_text(text: str, max_chars: int = settings.CHUNK_MAX_CHARS) -> List[str]:
    sentences = re.split(r"(?<=[.!?])\s+", text)
    chunks, current = [], ""
    for sent in sentences:
        sent = sent.strip()
        if not sent or len(sent) < settings.PDF_MIN_SENT_LEN:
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


def _build_web_sections(
    src_id: str,
    url: str,
    publisher: str,
    title: str,
    lines: List[str],
) -> List[Dict[str, str]]:
    """Hàm dùng chung: gộp các dòng của 1 mục, cắt chunk ~500 ký tự và gắn metadata."""
    full_text = re.sub(r"\s+", " ", " ".join(lines)).strip()
    if not full_text:
        return []

    sub_chunks = _chunk_long_text(full_text, max_chars=settings.CHUNK_MAX_CHARS)
    base_slug = _slugify(title)
    results: List[Dict[str, str]] = []

    for idx, chunk_text in enumerate(sub_chunks):
        results.append({
            "type": "web",
            "src_id": src_id,
            "chunk_id": _chunk_id(src_id, title, chunk_text, idx, len(sub_chunks)),
            "url": url,
            "title": title,
            "publisher": publisher,
            "tag": _classify_tag(title, chunk_text),
            "content": chunk_text,
        })
    return results


# ==============================================================================
# CÁC PARSER CHUYÊN BIỆT THEO TỪNG PUBLISHER
# ==============================================================================

def _parse_vinmec(soup: BeautifulSoup, src_id: str, url: str, publisher: str) -> List[Dict[str, str]]:
    """Vinmec: Chia section chuẩn theo cấu trúc thẻ tiêu đề h2, h3."""
    sections: List[Dict[str, str]] = []
    page_h1 = soup.find("h1")
    current_title = re.sub(r"\s+", " ", page_h1.get_text(" ", strip=True)).strip() if page_h1 else "Tổng quan"
    current_lines: List[str] = []

    root = soup.find("article") or soup.find("main") or soup
    for tag in root.find_all(["h2", "h3", "p", "li"]):
        text = re.sub(r"\s+", " ", tag.get_text(" ", strip=True)).strip()
        if not text:
            continue

        if tag.name in ("h2", "h3"):
            if len(text) < 3:
                continue
            if current_lines:
                sections.extend(_build_web_sections(src_id, url, publisher, current_title, current_lines))
                current_lines = []
            current_title = text
        else:
            if len(text) < settings.WEB_MIN_TEXT_LEN:
                continue
            if any(skip in text.lower() for skip in settings.WEB_SKIP_PHRASES):
                continue
            current_lines.append(text)

    if current_lines:
        sections.extend(_build_web_sections(src_id, url, publisher, current_title, current_lines))
    return sections


def _parse_bachmai(soup: BeautifulSoup, src_id: str, url: str, publisher: str) -> List[Dict[str, str]]:
    """Bệnh viện Bạch Mai (bachmai.gov.vn): Lấy toàn bộ nội dung trong .content-editor, cắt đều thành các chunk."""
    page_h1 = soup.find("h1") or soup.find("title")
    article_title = re.sub(r"\s+", " ", page_h1.get_text(" ", strip=True)).strip() if page_h1 else "Hướng dẫn Bệnh viện Bạch Mai"

    # Tìm đúng vùng content-editor (hỗ trợ cả class lẫn id)
    editor = soup.find(class_="content-editor") or soup.find(id="content-editor") or soup.find("article") or soup
    for noise in editor(["script", "style", "iframe", "table"]):
        noise.decompose()

    # Tách văn bản theo đoạn xuống dòng tự nhiên bên trong content-editor
    raw_blocks = editor.get_text(separator="\n", strip=True).splitlines()
    clean_lines: List[str] = []
    for line in raw_blocks:
        line = re.sub(r"\s+", " ", line).strip()
        if len(line) < settings.WEB_MIN_TEXT_LEN:
            continue
        if any(skip in line.lower() for skip in settings.WEB_SKIP_PHRASES):
            continue
        clean_lines.append(line)

    return _build_web_sections(src_id, url, publisher, article_title, clean_lines)


def _parse_generic_web(soup: BeautifulSoup, src_id: str, url: str, publisher: str) -> List[Dict[str, str]]:
    """Parser dự phòng cho các trang y tế khác (Tâm Anh, Bộ Y tế HTML, WHO...)."""
    for noise in soup(["script", "style", "nav", "header", "footer", "aside"]):
        noise.decompose()

    root = soup.find("article") or soup.find("main") or soup.body or soup
    page_h1 = root.find("h1") or soup.find("title")
    current_title = re.sub(r"\s+", " ", page_h1.get_text(" ", strip=True)).strip() if page_h1 else "Tổng quan"

    sections: List[Dict[str, str]] = []
    current_lines: List[str] = []

    for tag in root.find_all(["h2", "h3", "h4", "p", "li"]):
        text = re.sub(r"\s+", " ", tag.get_text(" ", strip=True)).strip()
        if not text:
            continue
        if tag.name in ("h2", "h3", "h4") and len(text) >= 3:
            if current_lines:
                sections.extend(_build_web_sections(src_id, url, publisher, current_title, current_lines))
                current_lines = []
            current_title = text
        elif len(text) >= settings.WEB_MIN_TEXT_LEN and not any(skip in text.lower() for skip in settings.WEB_SKIP_PHRASES):
            current_lines.append(text)

    if current_lines:
        sections.extend(_build_web_sections(src_id, url, publisher, current_title, current_lines))
    return sections


# Bảng ánh xạ domain -> hàm parser tương ứng
WEB_PARSERS: Dict[str, Callable[[BeautifulSoup, str, str, str], List[Dict[str, str]]]] = {
    "vinmec.com": _parse_vinmec,
    "bachmai.gov.vn": _parse_bachmai,
}


def extract_from_web(src_id: str, url: str) -> List[Dict[str, str]]:
    """Điều phối hàm bóc tách dựa trên domain của URL."""
    headers = {"User-Agent": "Mozilla/5.0"}
    resp = requests.get(url, headers=headers, timeout=20)
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")

    publisher = _detect_publisher(url)
    netloc = urlparse(url).netloc.lower().removeprefix("www.")

    parser_fn = _parse_generic_web
    for domain, fn in WEB_PARSERS.items():
        if domain in netloc:
            parser_fn = fn
            break

    return parser_fn(soup, src_id, url, publisher)


def extract_from_pdf(src_id: str, url: str) -> List[Dict[str, str]]:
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
        if any(w in full_text.lower() for w in settings.PDF_EXCLUDE_KEYWORDS):
            return

        sub_chunks = _chunk_long_text(full_text, max_chars=settings.CHUNK_MAX_CHARS)
        for idx, chunk_text in enumerate(sub_chunks):
            sections.append({
                "type": "pdf",
                "src_id": src_id,
                "chunk_id": _chunk_id(src_id, title, chunk_text, idx, len(sub_chunks)),
                "url": url,
                "title": title,
                "publisher": publisher,
                "tag": _classify_tag(title, chunk_text),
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