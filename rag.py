import math
from google.genai import types
import pymupdf  # PyMuPDF


def extract_pdf_text(pdf_bytes: bytes) -> str:
    """Extract plain text from PDF bytes; raise ValueError if unreadable or empty."""
    try:
        with pymupdf.open(stream=pdf_bytes, filetype="pdf") as doc:
            text = "\n".join(page.get_text("text") for page in doc).strip()
    except Exception as exc:
        raise ValueError(f"Could not read PDF file: {exc}") from exc

    # Scanned image PDFs have no text layer; fail fast instead of sending blank text to Gemini.
    if not text:
        raise ValueError("No extractable text found in PDF (it may be scanned/image-only).")
    return text


def chunk_text(text: str, chunk_size: int = 400, overlap: int = 50) -> list[str]:
    """Split text into overlapping chunks, merging tiny trailing fragments."""
    cleaned = " ".join(text.split())
    if not cleaned:
        return []
    step = max(1, chunk_size - overlap)
    chunks = [cleaned[i : i + chunk_size] for i in range(0, len(cleaned), step)]
    # Tiny trailing chunks (e.g. "89%") skew embedding similarity, so merge into the previous chunk.
    if len(chunks) > 1 and len(chunks[-1]) < 40:
        chunks[-2] = f"{chunks[-2]} {chunks.pop()}"
    return chunks


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    denom = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return sum(x * y for x, y in zip(a, b)) / denom if denom else 0.0


def retrieve_chunks(
    query: str,
    chunks: list[str],
    client,
    model: str = "gemini-embedding-001",
    top_k: int = 3,
    min_score: float = 0.52,
) -> list[str]:
    """Rank chunks by semantic similarity using Gemini embeddings."""
    if not query.strip() or not chunks:
        return []

    # Tag query vs document chunks separately so Gemini aligns questions with answers.
    q_vec = client.models.embed_content(
        model=model,
        contents=query,
        config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY"),
    ).embeddings[0].values
    d_vecs = [
        e.values
        for e in client.models.embed_content(
            model=model,
            contents=chunks,
            config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT"),
        ).embeddings
    ]

    scored = [
        (_cosine_similarity(q_vec, d_vec), chunk)
        for chunk, d_vec in zip(chunks, d_vecs)
    ]
    scored = [(score, chunk) for score, chunk in scored if score >= min_score]
    scored.sort(key=lambda item: item[0], reverse=True)
    return [chunk for _, chunk in scored[:top_k]]
