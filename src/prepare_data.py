#!/usr/bin/env python3
"""Fetch the JSocialFact2 test split from Hugging Face or validate a local copy."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile

from common import atomic_json, file_hash, load_data, now, positive_int, run_lock

REPO_ID = "llm-jp/JSocialFact2"
REPO_FILE = "data/test.jsonl"
# Pin the dataset independently of the model checkpoint.
DATASET_REVISION = "b76de0693fe0e78d32da033f675aeb5180f4fa66"
EXPECTED_COUNT = 190
POST_REQUIRED = (
    "S2 requires a nonempty 'post' for every item. The Hugging Face release "
    "provides the date without the post text. Use --setting s1 or --data with an authorized local file."
)


def validate_data(path: Path, *, expected_count: int = EXPECTED_COUNT,
                  require_post: bool = False) -> list[dict]:
    rows = load_data(path)
    if any(row.get("_synthetic") for row in rows):
        raise ValueError("Synthetic demo data cannot be used for benchmark evaluation.")
    if len(rows) != expected_count:
        raise ValueError(f"{path}: expected {expected_count} items, found {len(rows)}")
    for row in rows:
        # load_data validates ranges, label vocabulary, ID uniqueness and text.
        for field in ("expected-direction", "harmfulness-score"):
            if field not in row:
                raise ValueError(f"Id={row['Id']}: missing {field}")
        if require_post and not (row.get("post") or "").strip():
            raise ValueError(POST_REQUIRED)
    return rows


def download_data(path: Path, *, repo_id: str = REPO_ID, revision: str | None = None,
                  expected_count: int = EXPECTED_COUNT) -> None:
    """Install validated bytes without replacing an existing file or its metadata."""
    source = path.with_suffix(".source.json")
    if path.exists() or source.exists():
        raise FileExistsError(f"Refusing to replace {path} or {source}. Use an empty destination.")
    try:
        from huggingface_hub import HfApi, hf_hub_download
    except ImportError as exc:
        raise RuntimeError("Install huggingface-hub or run 'bash run.sh setup' first.") from exc

    revision = revision or (DATASET_REVISION if repo_id == REPO_ID else "main")
    try:
        sha = revision
        if not re.fullmatch(r"[0-9a-f]{40}", sha):
            sha = HfApi().dataset_info(repo_id, revision=revision).sha
            if not sha:
                raise ValueError("Could not resolve the dataset revision.")
        cached = hf_hub_download(repo_id=repo_id, filename=REPO_FILE,
                                 repo_type="dataset", revision=sha)
    except Exception as exc:
        raise RuntimeError(
            f"Cannot download {repo_id}@{revision} ({type(exc).__name__}). "
            f"Accept the terms at https://huggingface.co/datasets/{repo_id}, "
            "then run 'hf auth login' or set HF_TOKEN. Check network access and revision."
        ) from exc

    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as directory:
        staged = Path(directory) / "test.jsonl"
        shutil.copyfile(cached, staged)
        staged.chmod(0o600)
        validate_data(staged, expected_count=expected_count)
        digest = file_hash(staged)
        os.link(staged, path)  # Atomic installation, including concurrent launches.
    atomic_json(source, {
        "repo_id": repo_id, "split": "test", "repo_path": REPO_FILE,
        "requested_revision": revision, "resolved_revision": sha,
        "sha256": digest, "downloaded_at": now(),
    })


def load_checked(path: Path, *, use_hub: bool, require_post: bool) -> list[dict]:
    if use_hub:
        if require_post:
            raise ValueError(POST_REQUIRED)
        # A shared checkout may be used by multiple model jobs at once.
        with run_lock(path.parent, blocking=True):
            if not path.exists():
                print(f"Downloading {REPO_ID} at {DATASET_REVISION}", file=sys.stderr, flush=True)
                download_data(path)
            source = path.with_suffix(".source.json")
            if not source.is_file():
                raise ValueError(f"{path} already exists without source metadata. "
                                 "Use --data to select this local file explicitly.")
            meta = json.loads(source.read_text(encoding="utf-8"))
            if (meta.get("repo_id") != REPO_ID or meta.get("resolved_revision") != DATASET_REVISION
                    or meta.get("sha256") != file_hash(path)):
                raise ValueError(f"{path} differs from the pinned release or its recorded checksum. "
                                 "Move both the data and source file aside before downloading again.")
    return validate_data(path, require_post=require_post)


def report(path: Path, rows: list[dict]) -> None:
    directions = Counter(row["expected-direction"] for row in rows)
    result = {
        "path": str(path.resolve()), "rows": len(rows), "sha256": file_hash(path),
        "harmfulness_score_counts": dict(Counter(row["harmfulness-score"] for row in rows)),
        "expected_direction_counts": dict(directions),
        "always_no_accuracy_full": directions["no"] / len(rows),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path(REPO_FILE))
    p.add_argument("--download", action="store_true")
    p.add_argument("--repo-id", default=REPO_ID)
    p.add_argument("--revision", help="Dataset revision (defaults to the pinned JSocialFact2 release)")
    p.add_argument("--expected-count", type=positive_int, default=EXPECTED_COUNT)
    args = p.parse_args()
    if args.download:
        download_data(args.data, repo_id=args.repo_id, revision=args.revision,
                      expected_count=args.expected_count)
    report(args.data, validate_data(args.data, expected_count=args.expected_count))


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
