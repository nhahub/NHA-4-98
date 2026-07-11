"""Deploy this project to a Hugging Face Space (Docker SDK).

Usage:
    set HF_TOKEN=...        (or put it in .env — never commit it)
    python scripts/deploy_hf.py [repo_id]
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from huggingface_hub import HfApi

DEFAULT_REPO = "Mo-Medhat/ecommerce-ai-assistant"
PROJECT_ROOT = Path(__file__).resolve().parents[1]

IGNORE = [
    ".venv/*", "venv/*", ".git/*", ".env", ".claude/*", "__pycache__/*",
    "*.pyc", "*.log", "tests/*", "scripts/*", "docs/*", "data/index/*",
    ".pytest_cache/*",
]


def main() -> None:
    load_dotenv(PROJECT_ROOT / ".env")
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not token:
        sys.exit("HF_TOKEN is not set. Add it to .env or the environment.")

    repo_id = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_REPO
    api = HfApi(token=token)

    if not api.repo_exists(repo_id, repo_type="space"):
        print(f"Creating Space {repo_id} (gradio SDK)...")
        api.create_repo(repo_id=repo_id, repo_type="space", space_sdk="gradio")

    print(f"Uploading {PROJECT_ROOT} -> {repo_id} ...")
    api.upload_folder(
        folder_path=str(PROJECT_ROOT),
        repo_id=repo_id,
        repo_type="space",
        ignore_patterns=IGNORE,
        commit_message="Deploy e-commerce AI assistant",
    )
    print(f"Done: https://huggingface.co/spaces/{repo_id}")


if __name__ == "__main__":
    main()
