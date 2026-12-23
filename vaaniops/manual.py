"""Manual chunking + page-cited retrieval (Slice 2, Days 5-6).

Key rule: page numbers are preserved from the very first step, so every
answer can cite exactly one true page. Uses TF-IDF cosine similarity.
"""
from dataclasses import dataclass
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class Chunk:
    text: str
    page: int
    section: str = ""


def chunk_pages(pages: list[dict]) -> list[Chunk]:
    """Convert page dicts into Chunk objects without ever merging across pages."""
    chunks: list[Chunk] = []
    for p in pages:
        text = str(p.get("text", "")).strip()
        if not text:
            continue
        chunks.append(
            Chunk(
                text=text,
                page=int(p["page"]),
                section=str(p.get("section", "")).strip(),
            )
        )
    return chunks


def retrieve(chunks: list[Chunk], query: str, top_k: int = 3) -> list[Chunk]:
    """Return the top_k most relevant chunks (with their page numbers)."""
    if not chunks or not query.strip():
        return []

    corpus = [f"{c.section} {c.text}".strip() for c in chunks]
    vectorizer = TfidfVectorizer(stop_words="english")
    doc_matrix = vectorizer.fit_transform(corpus)
    query_vec = vectorizer.transform([query])

    scores = cosine_similarity(query_vec, doc_matrix).ravel()
    top_indices = scores.argsort()[::-1][:top_k]
    return [chunks[i] for i in top_indices if scores[i] > 0.0]