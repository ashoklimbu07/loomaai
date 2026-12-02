"""Store one embedding run (PDF or video) in Qdrant.

What: checks the run, writes one point per chunk (id, vector, metadata) and reads every point back.
Why: the embedding step only writes files; search needs them in a vector database.
How (build plane only; the Looma Box never runs it):
    python -m appai.cli.index_chunks --vectors data/vectors/<run>                 # dry run
    ... --write                                                                   # writes to Qdrant
Inputs: a run folder of appai/cli/embed_chunks.py and a running Qdrant (docs/qdrant.md).
Outputs: with --write, points in the collection chunks-<kind>-<model>-<revision>.
Side effects: Qdrant only, and only that collection. Points are deleted only with --write --delete-stale. No MongoDB.
Exit codes: 0 done; 1 the run or the stored points failed a check; 2 a setting is wrong or Qdrant can't be reached.
"""

import argparse
import logging
import os
import sys

from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import ApiException

from ..common.chunk_index import (ChunkIndexError, check_collection, delete_points, ensure_collection, load_run,
                                  stored_ids, upsert, verify)

logger = logging.getLogger(__name__)

DEFAULT_URL = "http://localhost:46333"  # the port docker-compose.yml publishes
TIMEOUT = int(os.getenv("QDRANT_TIMEOUT", "60"))  # seconds


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Parses command-line arguments."""
    parser = argparse.ArgumentParser(description="Store one embedding run in Qdrant (dry run unless --write).")
    parser.add_argument("--vectors", required=True, help="run folder of appai.cli.embed_chunks")
    parser.add_argument("--url", default=os.getenv("QDRANT_URL") or DEFAULT_URL, help="Qdrant (default: QDRANT_URL)")
    parser.add_argument("--write", action="store_true", help="write the points")
    parser.add_argument("--delete-stale", action="store_true",
                        help="with --write: delete old points of the same items that this run no longer has")
    return parser.parse_args(argv)


def run(args: argparse.Namespace, client: QdrantClient) -> int:
    """Runs the step; returns the exit code.

    Raises:
        ChunkIndexError: the run or the stored points failed a check.
        OSError, ApiException: a file is missing, or Qdrant failed.
    """
    index_run = load_run(args.vectors)
    exists = check_collection(client, index_run)
    stored, stale = stored_ids(client, index_run) if exists else (set(), set())
    deleted = 0
    if args.write:
        ensure_collection(client, index_run)
        upsert(client, index_run)
        verify(client, index_run)
        if args.delete_stale:  # after verify, so old points go only when the new ones are safely stored
            delete_points(client, index_run, stale)
            deleted = len(stale)
    if len(stale) > deleted:
        logger.warning("%d stale points of the same items stay in search; remove them with --write --delete-stale",
                       len(stale) - deleted)
    total = client.count(index_run.collection, exact=True).count if exists or args.write else 0
    chunks = len(index_run.chunks)
    print(f"collection={index_run.collection} chunks={chunks} dims={index_run.profile.dims} "
          f"new={chunks - len(stored)} replaced={len(stored)} stale={len(stale)} deleted={deleted} "
          f"points_in_collection={total} "
          f"output={'written and verified' if args.write else 'dry-run (nothing written)'}")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    args = parse_args(argv)
    try:
        return run(args, QdrantClient(url=args.url, timeout=TIMEOUT))
    except ChunkIndexError as error:
        logger.error("%s", error)
        return 1
    except (ValueError, OSError, ApiException) as error:
        logger.error("%s: %s", args.url if isinstance(error, ApiException) else "setting", error)
        return 2


if __name__ == "__main__":
    sys.exit(main())
