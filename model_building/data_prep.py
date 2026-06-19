"""Load, clean, split, and upload tourism train/test datasets."""

import os
import sys

import pandas as pd
from huggingface_hub import HfApi, create_repo, hf_hub_download
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from tourism_project.config import (
    DATASET_REPO,
    RAW_DATA_FILE,
    TEST_FILE,
    TEST_SIZE,
    TRAIN_FILE,
    RANDOM_STATE,
)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean the tourism dataset and remove unnecessary columns."""
    df = df.copy()

    # Remove index column if present and CustomerID (not useful for prediction)
    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])
    if "CustomerID" in df.columns:
        df = df.drop(columns=["CustomerID"])

    # Standardize categorical values
    df["Gender"] = df["Gender"].replace({"Fe Male": "Female"})
    df["Occupation"] = df["Occupation"].replace({"Free Lancer": "Freelancer"})
    df["MaritalStatus"] = df["MaritalStatus"].replace({"Unmarried": "Single"})

    return df


def load_raw_data() -> pd.DataFrame:
    """Load raw data from local file or Hugging Face dataset repo."""
    if os.path.exists(RAW_DATA_FILE):
        df = pd.read_csv(RAW_DATA_FILE, index_col=0)
    else:
        token = os.environ.get("HF_TOKEN")
        local_path = hf_hub_download(
            repo_id=DATASET_REPO,
            filename="tourism.csv",
            repo_type="dataset",
            token=token,
        )
        df = pd.read_csv(local_path, index_col=0)

    return clean_data(df)


def prepare_data():
    df = load_raw_data()
    print(f"Cleaned dataset shape: {df.shape}")
    print(f"Target distribution:\n{df['ProdTaken'].value_counts()}")

    train_df, test_df = train_test_split(
        df,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=df["ProdTaken"],
    )

    os.makedirs(os.path.dirname(TRAIN_FILE), exist_ok=True)
    train_df.to_csv(TRAIN_FILE, index=False)
    test_df.to_csv(TEST_FILE, index=False)
    print(f"Train set: {train_df.shape}, Test set: {test_df.shape}")

    token = os.environ.get("HF_TOKEN")
    if token:
        api = HfApi(token=token)
        create_repo(repo_id=DATASET_REPO, repo_type="dataset", exist_ok=True)
        for local_file, remote_name in [(TRAIN_FILE, "train.csv"), (TEST_FILE, "test.csv")]:
            api.upload_file(
                path_or_fileobj=local_file,
                path_in_repo=remote_name,
                repo_id=DATASET_REPO,
                repo_type="dataset",
                commit_message=f"Upload {remote_name}",
            )
        print(f"Train/test datasets uploaded to https://huggingface.co/datasets/{DATASET_REPO}")
    else:
        print("HF_TOKEN not set — train/test saved locally only.")

    return train_df, test_df


if __name__ == "__main__":
    prepare_data()
