from typing import List

from ..config import settings

try:
    import google.generativeai as genai
except Exception:
    genai = None


def _configure() -> bool:
    if not settings.GEMINI_API_KEY or genai is None:
        return False
    genai.configure(api_key=settings.GEMINI_API_KEY)
    return True


def _fallback_answer(chunks: List[str], question: str) -> str:
    if not chunks:
        return "I don't have enough information in the uploaded documents to answer that question."
    joined = "\n\n".join(chunks[:2]).strip()
    if not joined:
        return "I don't have enough information in the uploaded documents to answer that question."
    return (
        "Gemini is unavailable in this deployment right now. "
        "Here is the most relevant context I found:\n\n"
        f"{joined[:1500]}"
    )


def generate_answer(chunks: List[str], question: str) -> str:
    """Generate an answer using Gemini with retrieved chunks as context."""
    if not _configure():
        return _fallback_answer(chunks, question)

    model = genai.GenerativeModel(settings.GEMINI_MODEL)
    context = "\n\n".join(f"[Chunk {i + 1}] {c}" for i, c in enumerate(chunks))
    prompt = f"""You are a helpful assistant. Answer the user's question *only* using the provided context.
If the answer is not contained in the context, say you don't have enough information.

Context:
{context}

Question: {question}
Answer:"""
    resp = model.generate_content(prompt)
    return getattr(resp, "text", "").strip() or "No response generated."


def ocr_image_with_gemini(image_bytes: bytes) -> str:
    if not _configure():
        return ""

    model = genai.GenerativeModel(settings.GEMINI_MODEL)
    resp = model.generate_content([
        {"mime_type": "image/png", "data": image_bytes},
        "Extract all textual content from this image. Return plain text only.",
    ])
    return getattr(resp, "text", "") or ""
