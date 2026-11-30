import math
import re
from collections import Counter

import pymupdf  # PyMuPDF

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def extract_pdf_text(pdf_bytes: bytes) -> str:
    """Extract plain text from PDF bytes; raise ValueError if unreadable or empty."""
    try:
        with pymupdf.open(stream=pdf_bytes, filetype="pdf") as doc:
            text = "\n".join(page.get_text("text") for page in doc).strip()
    except Exception as exc:
        raise ValueError(f"Could not read PDF file: {exc}") from exc

    if not text:
        raise ValueError("No extractable text found in PDF (it may be scanned/image-only).")
    return text


def chunk_text(text: str, chunk_size: int = 400, overlap: int = 50) -> list[str]:
    """Split text into overlapping fixed-size character chunks."""
    cleaned = " ".join(text.split())
    if not cleaned:
        return []
    step = max(1, chunk_size - overlap)
    return [cleaned[i : i + chunk_size] for i in range(0, len(cleaned), step)]


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def retrieve_chunks(query: str, chunks: list[str], top_k: int = 3) -> list[str]:
    """Rank chunks against query using pure-Python TF-IDF and return top matches."""
    query_tokens = _tokenize(query)
    if not query_tokens or not chunks:
        return []

    chunk_tokens = [_tokenize(c) for c in chunks]
    n_docs = len(chunks)

    # Document frequency for each query term across chunks.
    df = {
        term: sum(1 for tokens in chunk_tokens if term in tokens)
        for term in set(query_tokens)
    }

    scored: list[tuple[float, str]] = []
    for chunk, tokens in zip(chunks, chunk_tokens):
        if not tokens:
            continue
        counts = Counter(tokens)
        score = 0.0
        for term in query_tokens:
            if counts[term] == 0:
                continue
            tf = counts[term] / len(tokens)
            idf = math.log((1 + n_docs) / (1 + df[term])) + 1.0
            score += tf * idf
        if score > 0:
            scored.append((score, chunk))

    scored.sort(key=lambda item: item[0], reverse=True)
    return [chunk for _, chunk in scored[:top_k]]
