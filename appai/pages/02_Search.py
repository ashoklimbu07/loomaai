"""Search page: ask a question, get the videos and PDF pages that answer it, and open them.

Settings (environment): SEARCH_MODEL_DIR (required), SEARCH_PROFILE, QDRANT_URL, CONTENT_BASE_URL.
See docs/search-ui.md.
"""

import os

import streamlit as st
from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import ApiException

from common.chunk_sources import PDF, VIDEO
from common.content_resolver import DEFAULT_CONTENT_URL, check_base_url
from common.embedding_profiles import PROFILES
from common.retrieval import ItemResult, NotIndexedError, RetrievalError, Retriever, build_retrievers
from common.search_cards import Card, escape_markdown, make_card

SECTIONS = {VIDEO: "🎬 Videos", PDF: "📄 Textbooks and PDFs"}  # shown left to right
# On a wide screen the page fits the window and each column of cards scrolls by itself. On a phone, where the columns
# are stacked, the page scrolls as usual. 21.5rem is the height of everything above and below the
# cards. The panel colors are see-through, so they work on a dark and a light theme.
STYLE = """<style>
[data-testid="stMainBlockContainer"] {padding: 3.5rem 2rem 0;}
[class*="st-key-card-"] [data-testid="stVerticalBlock"] {gap: 0.25rem;}
[class*="st-key-card-"] [data-testid="stMarkdownContainer"] {margin-bottom: 0;}
[class*="st-key-card-"] [data-testid="stCaptionContainer"] {margin-bottom: 0; color: inherit; opacity: 1;}
[class*="st-key-card-"] p {margin-bottom: 0;}
[class*="st-key-card-"] :is(button, a) {padding-left: 0.25rem; padding-right: 0.25rem; white-space: nowrap;}
[class*="st-key-list-"] {gap: 0.5rem;}
[data-testid="stVerticalBlockBorderWrapper"]:has(> div > [class*="st-key-card-"]) {
  border-color: rgba(128, 128, 128, 0.20);
}
[data-testid="stVerticalBlockBorderWrapper"]:has(> div > .st-key-panel-video) {
  background: rgba(128, 128, 128, 0.12); border-color: rgba(128, 128, 128, 0.20);
}
[data-testid="stVerticalBlockBorderWrapper"]:has(> div > .st-key-panel-pdf) {
  background: rgba(128, 128, 128, 0.05); border-color: rgba(128, 128, 128, 0.20);
}
@media (min-width: 641px) {
  [class*="st-key-list-"] {
    flex: none; height: calc(100vh - 21.5rem); overflow-y: auto; flex-wrap: nowrap; padding-right: 0.5rem;
  }
  [class*="st-key-list-"] > div {flex-shrink: 0;}
}
</style>"""


@st.cache_resource(show_spinner="Loading the search model...")
def load_retrievers(profile_name: str, model_dir: str, qdrant_url: str) -> dict:
    """Loads the model once and shares it between users."""
    return build_retrievers(QdrantClient(url=qdrant_url, timeout=60), tuple(SECTIONS), PROFILES[profile_name],
                            model_dir, chunks_per_item=1)


@st.dialog("Video", width="large")
def play(card: Card) -> None:
    """Plays the video in a popup. The browser loads it from the content server, not from this app."""
    st.markdown(f"**{escape_markdown(card.title)}**")
    st.video(card.url, autoplay=True)


def show_card(card: Card, key: str) -> None:
    """Draws one result."""
    with st.container(border=True, key=f"card-{key}"):
        text, action = st.columns([4, 1], vertical_alignment="center")
        facts = [f":gray-background[{escape_markdown(tag)}]" for tag in (card.subject, card.chapter) if tag]
        if card.details:
            facts.append(f":gray[{escape_markdown(' · '.join(card.details))}]")
        text.markdown(f"**{escape_markdown(card.title)}**")
        text.caption(" ".join(facts))
        with action:
            if card.url is None:
                st.caption(f"Not available: {card.problem}")
            elif card.kind == VIDEO:
                if st.button("▶ Play", key=f"play-{key}", type="primary", use_container_width=True):
                    play(card)
            else:
                st.link_button("Open", card.url, type="primary", use_container_width=True)


def find(retriever: Retriever, question: str) -> list[ItemResult] | None:
    """Returns the results, or None when nothing of this kind is stored yet."""
    try:
        return retriever.search(question)
    except NotIndexedError:
        return None


def show_section(kind: str, items: list[ItemResult] | None, content_url: str) -> None:
    """Draws one kind of content: its name, how many are shown, and the cards."""
    with st.container(border=True, key=f"panel-{kind}"):
        st.markdown(f"##### {SECTIONS[kind]} ({len(items or [])})")
        with st.container(key=f"list-{kind}"):
            if not items:
                st.markdown("Not in the search index yet." if items is None else "No match found.")
            for item in items or []:
                show_card(make_card(item, content_url), key=f"{kind}-{item.item_id}")


def search_page() -> None:
    """The whole page."""
    st.markdown(STYLE, unsafe_allow_html=True)  # fixed text only, nothing from the data
    st.subheader("Search Looma")
    profile, model_dir = os.getenv("SEARCH_PROFILE") or "mpnet", os.getenv("SEARCH_MODEL_DIR")
    if profile not in PROFILES or not model_dir:
        st.error(f"Set SEARCH_MODEL_DIR, and SEARCH_PROFILE to one of {', '.join(PROFILES)}. See docs/search-ui.md.")
        return
    question = st.text_input("What do you want to learn?", placeholder="why are identical twins different")
    if not question.strip():
        return
    try:
        content_url = check_base_url(os.getenv("CONTENT_BASE_URL") or DEFAULT_CONTENT_URL)
        retrievers = load_retrievers(profile, model_dir, os.getenv("QDRANT_URL") or "http://localhost:46333")
        results = {kind: find(retriever, question) for kind, retriever in retrievers.items()}
        total = sum(len(items or []) for items in results.values())
        st.caption(f"Showing {total} {'resource' if total == 1 else 'resources'}")
        for column, (kind, items) in zip(st.columns(len(results), gap="medium"), results.items()):
            with column:
                show_section(kind, items, content_url)
    except RetrievalError as error:
        st.error(f"This question can't be searched: {error}")
    except (ValueError, OSError, ImportError, ApiException) as error:
        st.error(f"Search is not working: {error}")


st.set_page_config(page_title="Search Looma", page_icon="🔎", layout="wide")
search_page()
