# Opening the content behind a search result

Turns a search result into the URL of its video or PDF.

```text
Chunk in Qdrant:  fp = ../content/TED/    fn = What_Is_Epigenetics.mp4
Base URL + path:  https://looma.website/content/TED/What_Is_Epigenetics.mp4
```

Chunks store the relative path only. Each machine sets its own base URL:

| Place | Base URL |
|---|---|
| Remote (default) | `https://looma.website/content` |
| Local | `http://localhost:<port>/content` |
| Looma Box | `http://<box address>/content` (not `localhost`: users open it from other devices) |

A web server at that address serves the content folder. Keep the same subfolders everywhere (`content/TED/...`).

## Run it

Set up search first: [retrieval.md](retrieval.md). Then, from the Looma-AI folder:

```bash
env/bin/python -m appai.cli.search_chunks "why are identical twins different" --profile e5-small --model-dir <model folder>
```

Ctrl+click the `Open:` link. To use another place, add `--content-url <base URL>` or set `CONTENT_BASE_URL` in the
shell (`.env` is not read).

## Test it locally

```bash
mkdir -p ~/looma-site/content/TED
curl -o ~/looma-site/content/TED/What_Is_Epigenetics.mp4 https://looma.website/content/TED/What_Is_Epigenetics.mp4
python3 -m http.server 8000 --bind 127.0.0.1 --directory ~/looma-site
```

In a second terminal, search with `--content-url http://localhost:8000/content`. Skipping within a video may not work
with this test server.

## Known limits

- It doesn't check that the file exists, and doesn't switch from local to remote.
- Videos open at the start; PDFs open at the chunk's first page.
- Files outside the content folder (such as `../ePaath/`) get no link.
- Not tried on a Looma Box or with real PDF chunks.
