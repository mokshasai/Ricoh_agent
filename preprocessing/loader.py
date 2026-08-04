"""Document loaders that aggressively preserve metadata (document name, section, page)."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class RawPage:
    """A single page / section extracted from a source document."""
    text: str
    page_number: int | None = None
    section_heading: str = "Unknown Section"
    document_name: str = ""
    source_path: str = ""
    file_type: str = ""


@dataclass
class LoadedDocument:
    """All pages/sections from a single file."""
    document_name: str
    source_path: str
    file_type: str
    pages: list[RawPage] = field(default_factory=list)


# ── Heading detection heuristic ──

_HEADING_PATTERN = re.compile(
    r"^(?:\d+\.[\d.]*\s+)?[A-Z][A-Za-z0-9 :&/\-–—]{3,80}$", re.MULTILINE
)


def _detect_section(text: str) -> str:
    """Return the last heading-like line found in a block of text."""
    matches = _HEADING_PATTERN.findall(text)
    return matches[-1].strip() if matches else "Unknown Section"


# ── PDF Loader (PyMuPDF) ──

def load_pdf(path: Path) -> LoadedDocument:
    import fitz  # PyMuPDF
    doc_name = path.stem
    pdf = fitz.open(str(path))
    pages: list[RawPage] = []
    for i, page in enumerate(pdf):
        text = page.get_text("text")
        if not text or not text.strip():
            continue
        pages.append(RawPage(
            text=text.strip(),
            page_number=i + 1,
            section_heading=_detect_section(text),
            document_name=doc_name,
            source_path=str(path),
            file_type="pdf",
        ))
    pdf.close()
    logger.info(f"Loaded PDF '{doc_name}': {len(pages)} pages")
    return LoadedDocument(doc_name, str(path), "pdf", pages)


# ── HTML Loader (BeautifulSoup) ──

def load_html(path: Path) -> LoadedDocument:
    from bs4 import BeautifulSoup
    doc_name = path.stem
    html = path.read_text(encoding="utf-8", errors="replace")
    soup = BeautifulSoup(html, "lxml")

    # Remove script / style
    for tag in soup(["script", "style", "nav", "footer", "header"]):
        tag.decompose()

    pages: list[RawPage] = []
    # Strategy: split by heading tags
    headings = soup.find_all(re.compile(r"^h[1-4]$", re.IGNORECASE))
    if headings:
        for idx, heading in enumerate(headings):
            section_title = heading.get_text(strip=True) or "Unknown Section"
            # Collect text between this heading and the next
            parts: list[str] = []
            for sibling in heading.next_siblings:
                if sibling.name and re.match(r"^h[1-4]$", sibling.name, re.IGNORECASE):
                    break
                text = sibling.get_text(separator="\n", strip=True) if hasattr(sibling, "get_text") else str(sibling).strip()
                if text:
                    parts.append(text)
            body = "\n".join(parts).strip()
            if body:
                pages.append(RawPage(
                    text=body,
                    page_number=idx + 1,
                    section_heading=section_title,
                    document_name=doc_name,
                    source_path=str(path),
                    file_type="html",
                ))
    else:
        # No headings found — treat as single page
        full_text = soup.get_text(separator="\n", strip=True)
        if full_text.strip():
            pages.append(RawPage(
                text=full_text.strip(),
                page_number=1,
                section_heading="Full Document",
                document_name=doc_name,
                source_path=str(path),
                file_type="html",
            ))

    logger.info(f"Loaded HTML '{doc_name}': {len(pages)} sections")
    return LoadedDocument(doc_name, str(path), "html", pages)


# ── DOCX Loader ──

def load_docx(path: Path) -> LoadedDocument:
    from docx import Document
    doc_name = path.stem
    doc = Document(str(path))
    pages: list[RawPage] = []
    current_heading = "Unknown Section"
    current_parts: list[str] = []
    section_idx = 0

    def _flush():
        nonlocal current_parts, section_idx
        body = "\n".join(current_parts).strip()
        if body:
            pages.append(RawPage(
                text=body,
                page_number=section_idx + 1,
                section_heading=current_heading,
                document_name=doc_name,
                source_path=str(path),
                file_type="docx",
            ))
            section_idx += 1
        current_parts = []

    for para in doc.paragraphs:
        if para.style and para.style.name and para.style.name.startswith("Heading"):
            _flush()
            current_heading = para.text.strip() or "Unknown Section"
        else:
            if para.text.strip():
                current_parts.append(para.text.strip())
    _flush()
    logger.info(f"Loaded DOCX '{doc_name}': {len(pages)} sections")
    return LoadedDocument(doc_name, str(path), "docx", pages)


# ── Dispatcher ──

def load_document(path: Path) -> LoadedDocument:
    suffix = path.suffix.lower()
    match suffix:
        case ".pdf":
            return load_pdf(path)
        case ".html" | ".htm":
            return load_html(path)
        case ".docx":
            return load_docx(path)
        case _:
            logger.warning(f"Unsupported file type: {suffix} for {path}")
            return LoadedDocument(path.stem, str(path), suffix, [])


def load_all_documents(data_dir: Path) -> list[LoadedDocument]:
    """Recursively load all supported documents from a directory."""
    docs: list[LoadedDocument] = []
    supported = {".pdf", ".html", ".htm", ".docx"}
    for p in sorted(data_dir.rglob("*")):
        if p.suffix.lower() in supported and p.is_file():
            try:
                docs.append(load_document(p))
            except Exception as e:
                logger.error(f"Failed to load {p}: {e}")
    logger.info(f"Loaded {len(docs)} documents from {data_dir}")
    return docs
