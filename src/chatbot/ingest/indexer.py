"""Incrementally index the knowledge folder into Qdrant.

Usage:
    uv run ingest            # index new/changed files, drop removed ones
    uv run ingest --rebuild  # wipe the collection and re-index everything
"""

import argparse
import hashlib
import json
import logging
import uuid
from pathlib import Path

from chatbot.config import get_settings
from chatbot.ingest.chunking import split_documents
from chatbot.ingest.loaders import discover, load_file
from chatbot.vectorstore import delete_source, get_client, get_vector_store

log = logging.getLogger(__name__)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def run(rebuild: bool = False) -> dict[str, int]:
    s = get_settings()
    if not s.knowledge_dir.is_dir():
        raise SystemExit(f"Knowledge folder not found: {s.knowledge_dir.resolve()}")

    client = get_client()
    manifest_path = s.data_dir / f"manifest__{s.collection_name}.json"
    if rebuild and client.collection_exists(s.collection_name):
        client.delete_collection(s.collection_name)
    manifest: dict[str, str] = (
        {} if rebuild or not manifest_path.exists() else json.loads(manifest_path.read_text())
    )
    store = get_vector_store(create=True)

    current = {p.relative_to(s.knowledge_dir).as_posix(): p for p in discover(s.knowledge_dir)}
    hashes = {src: _sha256(p) for src, p in current.items()}
    removed = [src for src in manifest if src not in current]
    changed = [src for src, h in hashes.items() if manifest.get(src) != h]

    for src in removed:
        delete_source(client, s.collection_name, src)
        manifest.pop(src)
        log.info("removed  %s", src)

    chunks_added = 0
    for src in changed:
        delete_source(client, s.collection_name, src)
        try:
            docs = load_file(current[src], src)
        except Exception:
            log.exception("failed   %s (skipped)", src)
            continue
        chunks = split_documents(docs, s.chunk_size, s.chunk_overlap)
        for i, c in enumerate(chunks):
            c.metadata["chunk"] = i
        if chunks:
            ids = [str(uuid.uuid5(uuid.NAMESPACE_URL, f"{src}#{i}")) for i in range(len(chunks))]
            store.add_documents(chunks, ids=ids)
        manifest[src] = hashes[src]
        chunks_added += len(chunks)
        log.info("indexed  %s (%d chunks)", src, len(chunks))

    s.data_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2))
    stats = {
        "files": len(current),
        "indexed": len(changed),
        "removed": len(removed),
        "unchanged": len(current) - len(changed),
        "chunks_added": chunks_added,
    }
    log.info("done: %s  (collection=%s)", stats, s.collection_name)
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--rebuild", action="store_true", help="drop and fully re-index")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    run(rebuild=args.rebuild)


if __name__ == "__main__":
    main()
