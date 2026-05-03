"""utils.py — Text pre-processing and PDF extraction helpers."""

from __future__ import annotations

import re
import io
import logging

logger = logging.getLogger(__name__)


def clean_text(text: str) -> str:
    """
    Normalise raw resume / JD text:
      - collapse excessive whitespace
      - remove non-printable / control characters
      - keep meaningful punctuation
    """
    # Remove non-printable chars (keep newlines/tabs)
    text = re.sub(r'[^\x09\x0A\x0D\x20-\x7E\u00A0-\uFFFF]', ' ', text)
    # Collapse 3+ newlines to 2
    text = re.sub(r'\n{3,}', '\n\n', text)
    # Collapse multiple spaces
    text = re.sub(r'[ \t]{2,}', ' ', text)
    # Strip leading/trailing whitespace per line
    lines = [line.strip() for line in text.splitlines()]
    text = '\n'.join(lines).strip()
    return text


def extract_text_from_pdf(uploaded_file) -> str:
    """
    Extract plain text from a Streamlit UploadedFile (PDF).
    Falls back gracefully if pdfplumber isn't available.
    """
    try:
        import pdfplumber
        raw = uploaded_file.read()
        with pdfplumber.open(io.BytesIO(raw)) as pdf:
            pages_text = []
            for page in pdf.pages:
                t = page.extract_text()
                if t:
                    pages_text.append(t)
        return "\n\n".join(pages_text)

    except ImportError:
        logger.warning("pdfplumber not installed — falling back to PyPDF2")
        try:
            import PyPDF2
            raw = uploaded_file.read()
            reader = PyPDF2.PdfReader(io.BytesIO(raw))
            texts = []
            for page in reader.pages:
                t = page.extract_text()
                if t:
                    texts.append(t)
            return "\n\n".join(texts)
        except Exception as e:
            logger.error(f"PDF extraction failed: {e}")
            return ""

    except Exception as e:
        logger.error(f"PDF extraction error: {e}")
        return ""


def split_into_sections(text: str) -> dict[str, str]:
    """
    Heuristically split resume text into named sections.
    Returns a dict of { section_name: section_text }.
    """
    SECTION_RE = re.compile(
        r'^(?P<header>'
        r'(?:skills?|experience|education|projects?|summary|objective'
        r'|certifications?|publications?|awards?|achievements?'
        r'|work\s+history|employment|profile|about|contact)'
        r')\s*[:\-]?\s*$',
        re.IGNORECASE | re.MULTILINE,
    )

    sections: dict[str, str] = {}
    lines = text.splitlines()
    current_header = "preamble"
    current_lines: list[str] = []

    for line in lines:
        m = SECTION_RE.match(line.strip())
        if m:
            if current_lines:
                sections[current_header] = "\n".join(current_lines).strip()
            current_header = m.group("header").lower().split()[0]
            current_lines = []
        else:
            current_lines.append(line)

    if current_lines:
        sections[current_header] = "\n".join(current_lines).strip()

    return sections


def truncate_for_display(text: str, max_words: int = 80) -> str:
    words = text.split()
    if len(words) <= max_words:
        return text
    return " ".join(words[:max_words]) + "…"
