"""Turn a stored chunk into the URL of the video or PDF it came from.

What: takes the file's path inside Looma's content folder from the chunk, and puts this machine's base URL in front.
Why: the chunks hold relative paths only, so the same chunks work with looma.website, a local server and the Looma Box.
How: imported by appai/cli/search_chunks.py.
Inputs: a chunk as stored in Qdrant, and the URL where the content folder is served.
Outputs: a URL string.
Side effects: none. It doesn't check that the file exists.
"""

from pathlib import PurePosixPath
from urllib.parse import quote, urlsplit

from .chunk_sources import PDF, VIDEO

# Same as in activity.py, which is not imported because it loads the PDF library.
LOOMA_CONTENT_PREFIX = "../content/"
DEFAULT_CONTENT_URL = "https://looma.website/content"
DEFAULT_VIDEO_FOLDER = LOOMA_CONTENT_PREFIX + "videos/"  # as in activity_video.py, when fp is missing


class ContentPathError(Exception):
    """The chunk doesn't say which file to open, or its file is outside the content folder."""


def check_base_url(base_url: str) -> str:
    """Returns the base URL without a trailing slash.

    Raises:
        ValueError: it is not a plain http(s) URL.
    """
    parts = urlsplit(base_url)
    if parts.scheme not in ("http", "https") or not parts.hostname or parts.query or parts.fragment:
        raise ValueError(f"the content URL must look like {DEFAULT_CONTENT_URL}, not {base_url!r}")
    return base_url.rstrip("/")


def relative_path(chunk: dict) -> str:
    """Returns the file's path inside the content folder, such as "TED/What_Is_Epigenetics.mp4".

    A video's path is fp + fn (its "file" is the caption text). A PDF's path is "file".

    Raises:
        ContentPathError: no file name, an unknown source_type, or a path outside the content folder.
    """
    kind = chunk.get("source_type")
    if kind == VIDEO:
        folder, name = chunk.get("fp") or DEFAULT_VIDEO_FOLDER, chunk.get("fn")
    elif kind == PDF:
        folder, name = "", chunk.get("file")
    else:
        raise ContentPathError(f"unknown source_type {kind!r}")
    if not name:
        raise ContentPathError("no file name")
    stored = f"{folder.rstrip('/')}/{name}" if folder else name
    path = PurePosixPath(stored.removeprefix(LOOMA_CONTENT_PREFIX))
    if path.is_absolute() or ".." in path.parts:
        raise ContentPathError(f"outside the content folder: {stored}")
    return str(path)


def resolve_url(chunk: dict, base_url: str) -> str:
    """Returns the URL that opens the chunk's video, or its PDF at the chunk's first page.

    Raises:
        ContentPathError: see relative_path.
        ValueError: see check_base_url.
    """
    url = f"{check_base_url(base_url)}/{quote(relative_path(chunk))}"
    pages = chunk.get("pdf_pages")
    return f"{url}#page={pages[0]}" if chunk["source_type"] == PDF and pages else url
