# Search page

Ask a question and open the videos and PDF pages that answer it. It uses [retrieval.md](retrieval.md) to find them and
[content-resolver.md](content-resolver.md) to link to them.

| Card | Place | Shows | Opens |
|---|---|---|---|
| Video | left, grey panel | title, subject, chapter, source | a player in a popup |
| PDF | right, lighter grey panel | title, subject, chapter, page | the PDF at that page, in a new tab |

Each heading shows how many cards are in its column, and the line above them shows the total. A column shows the results above the minimum score,
at most **Max results** (default 10, set in the box next to it; the same for both models).
On a wide screen the page fits the window and each column scrolls by itself; on a phone the page scrolls.

Under the model picker, the **Minimum score** box sets the cutoff: results scoring below it are hidden. Each model starts at
its own measured value (`min_score` in `appai/common/embedding_profiles.py`: mpnet 0.40, e5-small 0.84) and keeps
its own value when you switch models. **Reset** puts it back. A changed value lasts for your browser session
only; to change the default, edit `min_score` in the profile.

A field the chunk doesn't have is left out. PDFs show "Not in the search index yet" until PDF chunks are stored.

## Run it

On your machine, from the Looma-AI folder:

```bash
SEARCH_MODELS_DIR=<models folder> PYTHONPATH=appai env/bin/streamlit run appai/pages/02_Search.py --server.port 4701
```

Open <http://localhost:4701>.

In the app (Docker), with one folder per model in `~/models`:

```bash
docker compose up -d looma-streamlit
```

Open <http://localhost:47000/loomaai> and choose **Search**.

| Setting | Default | Meaning |
|---|---|---|
| `SEARCH_PROFILE` | `mpnet` | model selected first: `mpnet` or `e5-small`; its chunks must be stored, and `e5-small` needs `onnxruntime` in the image |
| `SEARCH_MODELS_DIR` | none (Docker: `/models`) | folder with one folder per model (`mpnet`, `e5-small`) |
| `SEARCH_MODELS` | `~/models` | Docker only: folder mounted at `/models` |
| `CONTENT_BASE_URL` | `https://looma.website/content` | where the content folder is served |
| `QDRANT_URL` | `http://localhost:46333` | vector database |

## Known limits

- Videos and PDFs are separate columns; their results are not ranked together.
- No thumbnails, and videos start at the beginning.
- mpnet is English only. With e5-small, some off-topic questions still get results.
- PDF cards were tested with made-up results only.
