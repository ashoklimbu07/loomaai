# Search page

Ask a question and open the videos and PDF pages that answer it. It uses [retrieval.md](retrieval.md) to find them and
[content-resolver.md](content-resolver.md) to link to them.

| Card | Place | Shows | Opens |
|---|---|---|---|
| Video | left, grey panel | title, subject, chapter, source | a player in a popup |
| PDF | right, lighter grey panel | title, subject, chapter, page | the PDF at that page, in a new tab |

Each heading shows how many cards are in its column, and the line above them shows the total. A column has at most 5.
On a wide screen the page fits the window and each column scrolls by itself; on a phone the page scrolls.

A field the chunk doesn't have is left out. PDFs show "Not in the search index yet" until PDF chunks are stored.

## Run it

On your machine, from the Looma-AI folder:

```bash
SEARCH_MODEL_DIR=<models folder>/mpnet PYTHONPATH=appai env/bin/streamlit run appai/pages/02_Search.py --server.port 4701
```

Open <http://localhost:4701>.

In the app (Docker), with one folder per model in `~/models`:

```bash
docker compose up -d looma-streamlit
```

Open <http://localhost:47000/loomaai> and choose **Search**.

| Setting | Default | Meaning |
|---|---|---|
| `SEARCH_PROFILE` | `mpnet` | `mpnet` or `e5-small`; its chunks must be stored, and `e5-small` needs `onnxruntime` in the image |
| `SEARCH_MODEL_DIR` | none (Docker: `/models/<profile>`) | that model's folder |
| `SEARCH_MODELS` | `~/models` | Docker only: folder mounted at `/models` |
| `CONTENT_BASE_URL` | `https://looma.website/content` | where the content folder is served |
| `QDRANT_URL` | `http://localhost:46333` | vector database |

## Known limits

- Videos and PDFs are separate columns; their results are not ranked together.
- No thumbnails, and videos start at the beginning.
- mpnet is English only. With e5-small, some off-topic questions still get results.
- PDF cards were tested with made-up results only.
