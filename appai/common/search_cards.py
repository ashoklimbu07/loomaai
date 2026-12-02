"""Turn search results into what a search page shows.

What: make_card() takes one result (a video or a PDF) and returns the texts and the link of its card.
Why: the page only draws cards, so another page can show the same results without repeating these rules.
How: imported by appai/pages/02_Search.py.
Inputs: an ItemResult of retrieval.py, and the URL where the content folder is served.
Outputs: Card objects. A field the chunk doesn't have is left out, never guessed.
Side effects: none.
"""

import re
from dataclasses import dataclass

from .chunk_sources import PDF, VIDEO
from .content_resolver import ContentPathError, resolve_url
from .retrieval import ItemResult

# Characters Streamlit's Markdown gives a meaning; titles must show as they are.
MARKDOWN = re.compile(r"([\\`*_{}\[\]()#+\-.!|$~:<>])")


@dataclass(frozen=True)
class Card:
    """One result. Either url or problem is set."""

    kind: str            # VIDEO or PDF
    title: str
    subject: str         # "Science › Biology › Cells"; empty when unknown
    chapter: str         # "Chapter 10S04"; empty when Looma has none
    details: list[str]   # short facts, such as "Page 95"
    url: str | None
    problem: str | None  # why there is no link


def escape_markdown(text: str) -> str:
    """Returns text that Streamlit shows literally."""
    return MARKDOWN.sub(r"\\\1", text)


def _page(chunk: dict) -> str | None:
    """The page students see in the book; the PDF's own number when that is unknown."""
    printed, pdf = chunk.get("printed_pages") or [], chunk.get("pdf_pages") or []
    if printed and printed[0] is not None:
        return f"Page {printed[0]}"
    return f"PDF page {pdf[0]}" if pdf else None


def _subject(chunk: dict) -> str:
    subject = chunk.get("subject") or {}
    return " › ".join(str(subject[key]) for key in ("key1", "key2", "key3", "key4") if subject.get(key))


def _chapter(chunk: dict) -> str:
    chapters = ", ".join(chunk.get("ch_id") or [])
    return f"Chapter {chapters}" if chapters else ""


def _details(chunk: dict) -> list[str]:
    fact = _page(chunk) if chunk.get("source_type") == PDF else chunk.get("src")
    return [fact] if fact else []


def make_card(item: ItemResult, content_url: str) -> Card:
    """Returns the card of one result, from its best chunk.

    Raises:
        ValueError: content_url is not a plain http(s) URL.
    """
    chunk = item.chunks[0].metadata
    url = problem = None
    try:
        url = resolve_url(chunk, content_url)
    except ContentPathError as error:
        problem = str(error)
    name = chunk.get("fn") if chunk.get("source_type") == VIDEO else chunk.get("file")
    return Card(chunk.get("source_type"), item.title or name or "Untitled", _subject(chunk), _chapter(chunk),
                _details(chunk), url, problem)
