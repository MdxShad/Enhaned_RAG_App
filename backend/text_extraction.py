from io import BytesIO
from typing import Tuple
import re

try:
    import magic as filemagic
except Exception:
    try:
        import magic
        filemagic = magic
    except Exception:
        filemagic = None

try:
    from PyPDF2 import PdfReader
except Exception:
    PdfReader = None

try:
    from docx import Document
except Exception:
    Document = None

try:
    from PIL import Image
except Exception:
    Image = None

try:
    import pytesseract
except Exception:
    pytesseract = None

from .ai_providers.gemini_provider import ocr_image_with_gemini


def _detect_mime(content: bytes, filename: str) -> str:
    if filemagic:
        try:
            return filemagic.from_buffer(content, mime=True)
        except Exception:
            pass
    ext = (filename or "").lower()
    if ext.endswith(".pdf"):
        return "application/pdf"
    if ext.endswith(".docx"):
        return "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    if ext.endswith(".txt") or ext.endswith(".md"):
        return "text/plain"
    if any(ext.endswith(x) for x in [".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp"]):
        return "image/*"
    return "application/octet-stream"


def extract_text_from_file(filename: str, file_bytes: bytes, use_gemini_vision: bool = True) -> Tuple[str, str]:
    mime = _detect_mime(file_bytes, filename)
    if mime == "application/pdf":
        return extract_text_from_pdf(file_bytes), mime
    if mime == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
        return extract_text_from_docx(file_bytes), mime
    if mime.startswith("text/"):
        return extract_text_from_text(file_bytes), mime
    if mime.startswith("image/") or mime == "image/*":
        if use_gemini_vision:
            try:
                txt = ocr_image_with_gemini(file_bytes)
                if txt and txt.strip():
                    return txt, mime
            except Exception:
                pass
        return extract_text_from_image(file_bytes), mime
    return extract_text_from_text(file_bytes), mime


def extract_text_from_pdf(file_bytes: bytes) -> str:
    if PdfReader is None:
        return extract_text_from_text(file_bytes)
    try:
        reader = PdfReader(BytesIO(file_bytes))
        return "\n".join((page.extract_text() or "") for page in reader.pages)
    except Exception:
        return ""


def extract_text_from_docx(file_bytes: bytes) -> str:
    if Document is None:
        return extract_text_from_text(file_bytes)
    try:
        doc = Document(BytesIO(file_bytes))
        return "\n".join(para.text for para in doc.paragraphs)
    except Exception:
        return ""


def extract_text_from_text(file_bytes: bytes) -> str:
    try:
        return file_bytes.decode("utf-8", errors="ignore")
    except Exception:
        return file_bytes.decode("latin-1", errors="ignore")


def extract_text_from_image(file_bytes: bytes) -> str:
    if Image is None or pytesseract is None:
        return ""
    try:
        img = Image.open(BytesIO(file_bytes))
        return pytesseract.image_to_string(img)
    except Exception:
        return ""


def normalize_whitespace(s: str) -> str:
    s = re.sub(r"\r\n|\r|\n", " \n ", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip()
