"""Register raw tourism dataset on Hugging Face Hub."""

import os
import sys

from huggingface_hub import HfApi, create_repo

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from tourism_project.config import DATASET_REPO, RAW_DATA_FILE


def register_dataset():
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise ValueError("HF_TOKEN environment variable is not set.")

    api = HfApi(token=token)
    create_repo(repo_id=DATASET_REPO, repo_type="dataset", exist_ok=True)

    api.upload_file(
        path_or_fileobj=RAW_DATA_FILE,
        path_in_repo="tourism.csv",
        repo_id=DATASET_REPO,
        repo_type="dataset",
        commit_message="Register raw tourism dataset",
    )
    print(f"Dataset uploaded to https://huggingface.co/datasets/{DATASET_REPO}")


if __name__ == "__main__":
    register_dataset()
