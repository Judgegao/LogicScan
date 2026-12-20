"""Embed the call-chain summaries (descriptions table) with the embedding model (LOGICSCAN_RETRIEVAL_MODEL, default
intfloat/e5-large-v2) through the OpenRouter API and write a FAISS index: one vector per distinct call chain
(source_hash), not per function row. Settings come from .env.

  .venv/bin/python LogicMiner/embed_descriptions.py --limit 1000

--out gets description_index.faiss (IndexFlatIP over L2-normalized vectors, i.e. cosine), source_hashes.txt (line i is
the source_hash of vector i; join functions on source_hash for its function rows) and manifest.json. All call chains
are indexed: excluding benchmark contracts is left to query time, since one source_hash can be shared by many
contracts. The query side must embed with the same model and prefix.

Each completed batch is added to FAISS and saved to --out. Re-running the same command resumes from the
saved index and source_hashes.txt. Resume requires unchanged input descriptions and embedding settings.
"""
import argparse
import hashlib
import json
import sqlite3
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timezone
from itertools import islice
from pathlib import Path

import faiss
import numpy as np
import requests

from describe import PROMPT_VERSION
from LogicChecker.config import REPO_ROOT, embedding_endpoint

EMBEDDING = embedding_endpoint()  # describe already loaded .env
MODEL = EMBEDDING.model
PREFIX = "query: "  # e5 symmetric-task prefix; the query side reads it from manifest.json
BASE_URL = EMBEDDING.base_url
SESSION = requests.Session()  # pooled TLS connections, see describe.SESSION
SESSION.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=32))
RETRIES = 6


def embed(texts):
    """Vectors for texts, in order. Retries rate limits, server errors and dropped connections."""
    if not EMBEDDING.api_key:
        raise RuntimeError("OPENROUTER_API_KEY is not set")
    for attempt in range(RETRIES):
        try:
            response = SESSION.post(f"{BASE_URL}/embeddings",
                                    headers={"Authorization": f"Bearer {EMBEDDING.api_key}"},
                                    json={"model": MODEL, "input": texts}, timeout=120)
            if response.status_code != 429 and response.status_code < 500:
                response.raise_for_status()  # other 4xx (expired key, no credit) are not transient
                data = response.json().get("data")
                if data and len(data) == len(texts):
                    data.sort(key=lambda item: item["index"])
                    if [item["index"] for item in data] == list(range(len(texts))):
                        return np.array([item["embedding"] for item in data], dtype="float32")
            error = f"HTTP {response.status_code}: {response.text[:300]}"
        except requests.HTTPError:
            raise
        except (requests.RequestException, ValueError) as exc:  # ValueError: truncated JSON body
            error = repr(exc)
        if attempt == RETRIES - 1:
            raise RuntimeError(f"embedding failed after {RETRIES} attempts: {error}")
        time.sleep(2 ** attempt)


def write_text_atomic(path, text):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def save_index(out, index, source_hashes, manifest):
    temporary = out / "description_index.faiss.tmp"
    faiss.write_index(index, str(temporary))
    # Publish the append-only mapping first; after interruption, index.ntotal determines its valid prefix.
    write_text_atomic(out / "source_hashes.txt", "".join(f"{value}\n" for value in source_hashes))
    temporary.replace(out / "description_index.faiss")
    manifest.update(built_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    embedding_dimension=index.d, row_count_embedded=index.ntotal)
    write_text_atomic(out / "manifest.json", json.dumps(manifest, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--db", type=Path, default=REPO_ROOT / "data/sourcify_call_chains.db")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "data/sourcify_e5_large_v2_faiss")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, help="only the first N call chains (smoke test)")
    args = parser.parse_args()
    if args.batch_size <= 0 or args.workers <= 0 or (args.limit is not None and args.limit <= 0):
        parser.error("--batch-size, --workers and --limit must be positive")

    query = "SELECT source_hash, description FROM descriptions ORDER BY source_hash"
    with sqlite3.connect(f"{args.db.resolve().as_uri()}?mode=ro", uri=True) as source:
        rows = source.execute(query + (f" LIMIT {args.limit:d}" if args.limit else "")).fetchall()
    if not rows:
        raise RuntimeError("The descriptions table is empty")
    fingerprint = hashlib.sha256()
    for row in rows:
        fingerprint.update(json.dumps(row).encode())
    rows = [(source_hash, PREFIX + description) for source_hash, description in rows]

    args.out.mkdir(parents=True, exist_ok=True)
    settings = {"model_name": MODEL, "query_prefix": PREFIX,
                "description_prompt_version": PROMPT_VERSION,
                "embedding_api": f"{BASE_URL}/embeddings", "input_fingerprint": fingerprint.hexdigest()}
    manifest_path = args.out / "manifest.json"
    index_path = args.out / "description_index.faiss"
    manifest = {
        **settings, "source_database": str(args.db),
        "document_prefix": PREFIX,
        "similarity": "cosine_via_l2_normalized_inner_product",
        "faiss_index_type": "IndexFlatIP",
        "id_mapping": "vector i = line i of source_hashes.txt",
        "row_count_embedded": 0,
    }
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        # shortcut: resume requires unchanged inputs; add per-row hashes when incremental dataset updates are needed.
        if any(manifest.get(key) != value for key, value in settings.items()):
            raise RuntimeError("Saved FAISS input or embedding settings mismatch; use a different --out")
    elif index_path.exists():
        raise RuntimeError("Saved FAISS index has no manifest")
    else:
        write_text_atomic(manifest_path, json.dumps(manifest, indent=2))

    index = faiss.read_index(str(index_path)) if index_path.exists() else None
    source_hashes = []
    if index is not None:
        source_hashes = (args.out / "source_hashes.txt").read_text().splitlines()[:index.ntotal]
        if (len(source_hashes) != index.ntotal or len(set(source_hashes)) != len(source_hashes)
                or not set(source_hashes).issubset({row[0] for row in rows})):
            raise RuntimeError("Saved FAISS index and source_hashes.txt do not match")
    saved = set(source_hashes)
    pending = [row for row in rows if row[0] not in saved]
    saved_count = len(source_hashes)
    print(f"call chains: {len(rows)}; saved: {saved_count}; to embed: {len(pending)} in "
          f"{(len(pending) + args.batch_size - 1) // args.batch_size} requests", flush=True)
    batches = iter([pending[i:i + args.batch_size] for i in range(0, len(pending), args.batch_size)])
    start = time.monotonic()
    error = None
    with ThreadPoolExecutor(args.workers) as pool:
        futures = {pool.submit(embed, [row[1] for row in batch]): batch
                   for batch in islice(batches, args.workers)}
        while futures:
            done, _ = wait(futures, return_when=FIRST_COMPLETED)
            for future in done:
                batch = futures.pop(future)
                try:
                    vectors = np.asarray(future.result(), dtype="float32")
                    if (vectors.ndim != 2 or vectors.shape[0] != len(batch) or vectors.shape[1] == 0
                            or not np.isfinite(vectors).all()
                            or not np.all(np.linalg.norm(vectors, axis=1) > 0)):
                        raise ValueError("Invalid embedding vectors")
                    if index is not None and vectors.shape[1] != index.d:
                        raise ValueError("Embedding dimension mismatch")
                    faiss.normalize_L2(vectors)
                    if not np.allclose(np.linalg.norm(vectors, axis=1), 1):
                        raise ValueError("Invalid normalized embedding vectors")
                    if index is None:
                        index = faiss.IndexFlatIP(vectors.shape[1])
                    index.add(vectors)
                    source_hashes.extend(row[0] for row in batch)
                    save_index(args.out, index, source_hashes, manifest)
                    completed = index.ntotal - saved_count
                    elapsed = time.monotonic() - start
                    remaining = (len(pending) - completed) * elapsed / completed
                    print(f"{datetime.now():%H:%M:%S} saved FAISS {index.ntotal}/{len(rows)}; "
                          f"{completed / max(elapsed, 0.001):.1f} vectors/s; ETA {remaining / 60:.1f} min", flush=True)
                except Exception as exc:
                    error = error or exc
                    print(f"{datetime.now():%H:%M:%S} batch failed: {exc}; saving other in-flight results", flush=True)
            # Stop scheduling on failure, but preserve successful results already in flight.
            if error is None:
                for batch in islice(batches, len(done)):
                    futures[pool.submit(embed, [row[1] for row in batch])] = batch
    if error is not None:
        raise error
    if not pending:
        save_index(args.out, index, source_hashes, manifest)
    print(f"wrote {index.ntotal} vectors (dim {index.d}) to {args.out}", flush=True)


if __name__ == "__main__":
    main()
