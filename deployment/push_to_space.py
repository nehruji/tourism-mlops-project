"""Push deployment files to Hugging Face Spaces."""

import os
import sys

from huggingface_hub import HfApi, create_repo

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from tourism_project.config import DEPLOYMENT_DIR, SPACE_REPO


def push_to_space():
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise ValueError("HF_TOKEN environment variable is not set.")

    api = HfApi(token=token)
    create_repo(
        repo_id=SPACE_REPO,
        repo_type="space",
        space_sdk="docker",
        exist_ok=True,
    )

    api.upload_folder(
        folder_path=DEPLOYMENT_DIR,
        repo_id=SPACE_REPO,
        repo_type="space",
        commit_message="Deploy Streamlit tourism package prediction app",
    )
    print(f"Deployment pushed to https://huggingface.co/spaces/{SPACE_REPO}")


if __name__ == "__main__":
    push_to_space()
