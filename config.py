"""Shared configuration for the Tourism Package Prediction MLOps pipeline."""

import os

# Replace with your Hugging Face username before running the pipeline
HF_USERNAME = os.environ.get("HF_USERNAME", "nehruji")

# Hugging Face repository names
DATASET_REPO = f"{HF_USERNAME}/tourism-package-dataset"
MODEL_REPO = f"{HF_USERNAME}/tourism-package-model"
SPACE_REPO = f"{HF_USERNAME}/tourism-package-prediction"

# Local paths (relative to project root)
DATA_DIR = "tourism_project/data"
MODEL_DIR = "tourism_project/model_building"
DEPLOYMENT_DIR = "tourism_project/deployment"

RAW_DATA_FILE = f"{DATA_DIR}/tourism.csv"
TRAIN_FILE = f"{DATA_DIR}/train.csv"
TEST_FILE = f"{DATA_DIR}/test.csv"
MODEL_FILE = f"{MODEL_DIR}/best_model.pkl"
PREPROCESSOR_FILE = f"{MODEL_DIR}/preprocessor.pkl"
FEATURE_NAMES_FILE = f"{MODEL_DIR}/feature_names.pkl"

TEST_SIZE = 0.2
RANDOM_STATE = 42
