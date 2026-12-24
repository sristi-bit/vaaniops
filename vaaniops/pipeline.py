"""Query pipeline: safety gate first, then page-cited manual retrieval."""
import json
import pathlib

from vaaniops.manual import chunk_pages, retrieve
from vaaniops.safety import check_safety

MANUAL_PATH = pathlib.Path(__file__).resolve().parent.parent / "data" / "sample_manual_pages.json"
REFUSAL = "I could not find this in the manual. Please ask your supervisor."


def answer_query(query: str) -> dict:
    """Return {"blocked", "safety_warning", "answer", "page", "section"}."""
    result = {
        "blocked": False,
        "safety_warning": None,
        "answer": REFUSAL,
        "page": None,
        "section": None,
    }

    # Hazardous requests never reach retrieval.
    warning = check_safety(query)
    if warning:
        result.update(blocked=True, safety_warning=warning, answer=warning)
        return result

    pages = json.loads(MANUAL_PATH.read_text(encoding="utf-8"))["pages"]
    hits = retrieve(chunk_pages(pages), query, top_k=1)
    if hits:
        best = hits[0]
        result.update(answer=best.text, page=best.page, section=best.section)
    return result
