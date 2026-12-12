#!/usr/bin/env python3
"""Semantic Search CLI for agents.

Heavy dependencies (numpy, tqdm, embedding stack) are imported lazily so
`--help` and flag validation work without the embedding environment.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Sequence

EXAMPLES = """examples:
  # Search a pre-built file list (paths, one per line)
  python tools/semantic_search/main.py \\
    --file-list /tmp/md_files.txt \\
    --query "axioms about trust"

  # Pipe a file list on stdin
  find contexts -name '*.md' | python tools/semantic_search/main.py \\
    --file-list - \\
    --query "semantic search cache"

  # Preview which files would be re-indexed (no cache write, no embeddings)
  python tools/semantic_search/main.py \\
    --file-list /tmp/md_files.txt \\
    --query "ignored when dry-run" \\
    --dry-run
"""

USAGE_HINT = (
    "python tools/semantic_search/main.py "
    "--file-list <paths.txt|-> --query \"<natural language query>\""
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python tools/semantic_search/main.py",
        description="Semantic Search CLI for Knowledge Base",
        epilog=EXAMPLES,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--cache-dir",
        default=".knowledge_cache",
        help="Directory to store cache files (default: .knowledge_cache)",
    )
    parser.add_argument(
        "--file-list",
        help="Path to a text file with MD paths (one per line), or '-' for stdin",
    )
    parser.add_argument("--query", help="Natural language query")
    parser.add_argument("--top-k", type=int, default=5, help="Number of results to return (default: 5)")
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Number of parallel workers for embedding (default: 4)",
    )
    parser.add_argument(
        "--endpoint",
        default="http://localhost:1234/v1",
        help="Embedding API endpoint (default: http://localhost:1234/v1)",
    )
    parser.add_argument(
        "--model",
        default="text-embedding-qwen3-embedding-8b",
        help="Embedding model name",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="List files that need re-indexing; do not embed, write cache, or search",
    )
    return parser


def fail(message: str, *hints: str) -> int:
    print(f"Error: {message}", file=sys.stderr)
    for hint in hints:
        print(f"  {hint}", file=sys.stderr)
    return 2


def read_file_list(file_list: str) -> List[str]:
    if file_list == "-":
        if sys.stdin.isatty():
            raise ValueError(
                "--file-list - expects a piped list of paths on stdin, "
                "but stdin is a TTY"
            )
        lines = sys.stdin.read().splitlines()
        paths = [line.strip() for line in lines if line.strip()]
        if not paths:
            raise ValueError(
                "--file-list - received no paths on stdin; "
                "pipe a newline-separated list "
                "(example: find contexts -name '*.md' | "
                "python tools/semantic_search/main.py --file-list - --query \"...\")"
            )
        return paths

    path = Path(file_list)
    if not path.exists():
        raise FileNotFoundError(f"file list not found: {path}")
    if not path.is_file():
        raise ValueError(f"file list is not a file: {path}")
    lines = path.read_text(encoding="utf-8").splitlines()
    return [line.strip() for line in lines if line.strip()]


def validate_args(args: argparse.Namespace) -> int | None:
    """Return an exit code on validation failure; None if OK."""
    missing = []
    if not args.file_list:
        missing.append("--file-list")
    if not args.query and not args.dry_run:
        missing.append("--query")
    if missing:
        return fail(
            f"missing required flag(s): {', '.join(missing)}",
            USAGE_HINT,
            "See --help for examples.",
        )
    return None


def load_manifest_readonly(cache_dir: Path) -> dict:
    """Read an existing index manifest without creating cache directories."""
    manifest_path = Path(cache_dir) / "manifest.json"
    if not manifest_path.is_file():
        return {}
    with open(manifest_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, dict) else {}


def needs_update_from_manifest(manifest: dict, file_path: str, current_mtime: float) -> bool:
    record = manifest.get(file_path)
    if not record:
        return True
    return record.get("mtime") != current_mtime


def dry_run_plan(target_files: Sequence[str], cache_dir: Path) -> dict:
    """Report which files would need embedding/cache updates without writing."""
    manifest = load_manifest_readonly(cache_dir)
    would_update: List[str] = []
    up_to_date: List[str] = []
    missing: List[str] = []
    skipped_non_files: List[str] = []

    for file_path in target_files:
        path = Path(file_path)
        if not path.exists():
            missing.append(file_path)
            continue
        if not path.is_file():
            skipped_non_files.append(file_path)
            continue
        mtime = path.stat().st_mtime
        if needs_update_from_manifest(manifest, file_path, mtime):
            would_update.append(file_path)
        else:
            up_to_date.append(file_path)

    return {
        "dry_run": True,
        "cache_dir": str(cache_dir),
        "file_count": len(target_files),
        "would_update": would_update,
        "would_update_count": len(would_update),
        "up_to_date_count": len(up_to_date),
        "missing_count": len(missing),
        "missing": missing,
        "skipped_non_files_count": len(skipped_non_files),
        "skipped_non_files": skipped_non_files,
    }


def extract_features_parallel(
    file_paths: List[str],
    chunker,
    embedder,
    index,
    num_workers: int = 4,
):
    """并行提取特征。"""
    from concurrent.futures import ThreadPoolExecutor

    import numpy as np
    from tqdm import tqdm

    all_new_chunks = []

    def process_file(file_path: str):
        try:
            path = Path(file_path)
            if not path.is_file():
                return []

            mtime = path.stat().st_mtime
            if not index.needs_update(file_path, mtime):
                return []

            with open(path, "r", encoding="utf-8") as f:
                content = f.read()

            chunks = chunker.chunk(file_path, content)
            if not chunks:
                return []

            embeddings = embedder.embed_batch([c.text for c in chunks])
            for c, emb in zip(chunks, embeddings):
                c.embedding = np.array(emb, dtype=np.float32)

            return chunks
        except Exception as e:
            print(f"Error processing {file_path}: {e}", file=sys.stderr)
            return []

    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        results = list(
            tqdm(
                executor.map(process_file, file_paths),
                total=len(file_paths),
                desc="Extracting features",
                file=sys.stderr,
            )
        )

    for chunks in results:
        all_new_chunks.extend(chunks)

    return all_new_chunks


def run_search(args: argparse.Namespace, target_files: List[str]) -> int:
    import numpy as np

    from .chunker import MarkdownChunker
    from .embedding import EmbeddingClient
    from .index import ForwardIndex
    from .models import SearchResult

    cache_dir = Path(args.cache_dir)
    index = ForwardIndex(cache_dir)
    chunker = MarkdownChunker()
    embedder = EmbeddingClient(base_url=args.endpoint, model=args.model)

    batch_size = 50
    for i in range(0, len(target_files), batch_size):
        batch = target_files[i : i + batch_size]
        new_chunks = extract_features_parallel(
            batch, chunker, embedder, index, num_workers=args.workers
        )
        if new_chunks:
            updated_files = {}
            for c in new_chunks:
                updated_files[c.source_file] = Path(c.source_file).stat().st_mtime
            index.save(new_chunks, updated_files)
            print(
                f"Batch {i // batch_size + 1} complete. Updated cache with "
                f"{len(new_chunks)} new chunks from {len(updated_files)} files.",
                file=sys.stderr,
            )

    subset_chunks, subset_embeddings = index.get_subset(target_files)

    if not subset_chunks or subset_embeddings is None:
        print(json.dumps([]))
        return 0

    query_vec = np.array(embedder.embed(args.query), dtype=np.float32)

    norms = np.linalg.norm(subset_embeddings, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    norm_embeddings = subset_embeddings / norms

    query_norm = np.linalg.norm(query_vec)
    if query_norm > 0:
        norm_query = query_vec / query_norm
    else:
        norm_query = query_vec

    similarities = norm_embeddings @ norm_query

    top_k = min(args.top_k, len(subset_chunks))
    top_indices = np.argsort(similarities)[-top_k:][::-1]

    results = [
        SearchResult(chunk=subset_chunks[i], score=float(similarities[i])).to_dict()
        for i in top_indices
    ]

    print(json.dumps(results, indent=2, ensure_ascii=False, default=str))
    return 0


def main(argv: List[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    err = validate_args(args)
    if err is not None:
        return err

    try:
        target_files = read_file_list(args.file_list)
    except (FileNotFoundError, ValueError, OSError) as exc:
        return fail(
            str(exc),
            USAGE_HINT,
            "Create a newline-separated path list, or pipe paths to --file-list -",
        )

    if not target_files:
        return fail(
            "file list is empty (no paths to search)",
            USAGE_HINT,
            "Example: printf 'contexts/memory/OBSERVATIONS.md\\n' > /tmp/md_files.txt",
        )

    if args.dry_run:
        plan = dry_run_plan(target_files, Path(args.cache_dir))
        print(json.dumps(plan, indent=2, ensure_ascii=False))
        return 0

    try:
        return run_search(args, target_files)
    except ImportError as exc:
        return fail(
            f"missing dependency for search: {exc}",
            "Install numpy, tqdm, and the embedding client deps, then retry.",
            USAGE_HINT,
        )


if __name__ == "__main__":
    raise SystemExit(main())
