#!/usr/bin/env python
"""upload_resume.py — Resumable uploader for Hugging Face Hub datasets or model repos.

This script wraps `huggingface_hub.upload_folder` with automatic retry and
(optional) commit‑chunked uploads so that an unexpected断网/断电 won’t force you to重新开始。

It gracefully detects whether your installed *huggingface‑hub* supports the
`multi_commits` feature (≥ 0.20.0). If not, it will fall back to a single
commit upload **and** warn you to upgrade for true断点续传 support.

Example
-------
python upload_resume.py \
    --folder ~/.cache/huggingface/lerobot/zhou410/Agilex_pi0_towel_fold \
    --repo zhou410/Agilex_pi0_towel_fold \
    --repo-type dataset

Upgrade tip
-----------
If you see `upload_folder() got an unexpected keyword argument 'multi_commits'`,
run:
    pip install -U "huggingface_hub>=0.20.0"
then re‑launch the script.
"""
from __future__ import annotations

import argparse
import inspect
import logging
import os
import sys
import time
from pathlib import Path

from huggingface_hub import HfApi, login, upload_folder, __version__ as HF_VERSION

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


SUPPORTS_MULTI_COMMITS = "multi_commits" in inspect.signature(upload_folder).parameters
if not SUPPORTS_MULTI_COMMITS:
    logger.warning(
        "Your huggingface_hub %s doesn’t support multi_commits — resumable uploads will be limited. "
        "Please upgrade via `pip install -U huggingface_hub` for best results.",
        HF_VERSION,
    )


def parse_args() -> argparse.Namespace:  # noqa: D401
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Resumable uploader for Hugging Face Hub.")
    parser.add_argument("--folder", required=True, help="Local folder to upload (will be expanded & resolved).")
    parser.add_argument("--repo", required=True, help="Target repo-id, e.g. username/dataset_name")
    parser.add_argument(
        "--repo-type",
        default="dataset",
        choices=["dataset", "model", "space"],
        help="Hub repo type (default: dataset)",
    )
    parser.add_argument("--private", action="store_true", help="Create private repo if it doesn’t exist.")
    parser.add_argument("--max-retries", type=int, default=10, help="Maximum attempt count before giving up.")
    parser.add_argument(
        "--retry-wait",
        type=int,
        default=30,
        help="Seconds to wait before first retry (doubles each attempt).",
    )
    parser.add_argument(
        "--max-files-per-commit",
        type=int,
        default=1000,
        help="How many files to bundle into one commit when multi_commits is available.",
    )
    return parser.parse_args()


def ensure_login() -> None:
    """Make sure we are logged in to the Hub before uploading."""
    if os.getenv("HF_TOKEN"):
        logger.info("Logging in using HF_TOKEN environment variable…")
        login(token=os.getenv("HF_TOKEN"), add_to_git_credential=True)
    else:
        # `login()` will noop if already logged in via CLI config.
        login()


def main() -> None:
    args = parse_args()

    folder_path = Path(args.folder).expanduser().resolve()
    if not folder_path.is_dir():
        logger.error("Folder %s not found or is not a directory", folder_path)
        sys.exit(1)

    ensure_login()

    api = HfApi()

    # Auto-create repo if it doesn’t exist.
    try:
        api.repo_info(repo_id=args.repo, repo_type=args.repo_type)
        logger.info("Repo %s already exists.", args.repo)
    except Exception:
        logger.info("Creating repo %s (%s)…", args.repo, args.repo_type)
        api.create_repo(
            repo_id=args.repo,
            repo_type=args.repo_type,
            private=args.private,
            exist_ok=True,
        )

    attempt = 1
    wait = max(1, args.retry_wait)
    while attempt <= args.max_retries:
        try:
            logger.info("✨ Attempt %d/%d: starting upload…", attempt, args.max_retries)
            kwargs = {
                "folder_path": str(folder_path),
                "repo_id": args.repo,
                "repo_type": args.repo_type,
            }
            if SUPPORTS_MULTI_COMMITS:
                kwargs.update(
                    multi_commits=True,
                    multi_commits_verbose=True,
                    max_files_per_commit=args.max_files_per_commit,
                )
            upload_folder(**kwargs)  # type: ignore[arg-type]
            logger.info("�� Upload completed successfully!")
            break
        except KeyboardInterrupt:
            logger.warning("Interrupted by user — exiting without retry.")
            sys.exit(130)
        except Exception as exc:
            logger.error("Upload failed on attempt %d/%d: %s", attempt, args.max_retries, exc)
            if attempt == args.max_retries:
                logger.error("Reached maximum retries — giving up.")
                raise
            sleep_for = wait * (2 ** (attempt - 1))
            logger.info("Retrying in %d seconds…", sleep_for)
            time.sleep(sleep_for)
            attempt += 1


if __name__ == "__main__":
    main()
