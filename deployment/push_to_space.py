"""Push deployment files to Hugging Face Spaces."""

import os

from huggingface_hub import HfApi, create_repo

HF_USERNAME = os.environ.get("HF_USERNAME", "nehruji")
SPACE_REPO = f"{HF_USERNAME}/tourism-package-prediction"
DEPLOYMENT_DIR = os.path.dirname(os.path.abspath(__file__))

# Only upload files needed by the Space (exclude this script)
DEPLOY_FILES = [
    "README.md",
    "Dockerfile",
    "app.py",
    "requirements.txt",
    ".streamlit/config.toml",
]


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

    for filename in DEPLOY_FILES:
        local_path = os.path.join(DEPLOYMENT_DIR, filename)
        if not os.path.exists(local_path):
            print(f"Skipping missing file: {filename}")
            continue
        api.upload_file(
            path_or_fileobj=local_path,
            path_in_repo=filename,
            repo_id=SPACE_REPO,
            repo_type="space",
            commit_message=f"Update {filename} for Space deployment fix",
        )

    print(f"Deployment pushed to https://huggingface.co/spaces/{SPACE_REPO}")


if __name__ == "__main__":
    push_to_space()
