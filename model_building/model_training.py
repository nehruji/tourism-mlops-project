"""Train, tune, evaluate, and register the tourism package prediction model."""

import os
import pickle
import sys

import mlflow
import mlflow.sklearn
import pandas as pd
from huggingface_hub import HfApi, create_repo, hf_hub_download
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from tourism_project.config import (
    DATASET_REPO,
    FEATURE_NAMES_FILE,
    MODEL_DIR,
    MODEL_FILE,
    MODEL_REPO,
    PREPROCESSOR_FILE,
    TEST_FILE,
    TRAIN_FILE,
    RANDOM_STATE,
)

CATEGORICAL_FEATURES = [
    "TypeofContact",
    "Occupation",
    "Gender",
    "ProductPitched",
    "MaritalStatus",
    "Designation",
]
NUMERICAL_FEATURES = [
    "Age",
    "CityTier",
    "DurationOfPitch",
    "NumberOfPersonVisiting",
    "NumberOfFollowups",
    "PreferredPropertyStar",
    "NumberOfTrips",
    "Passport",
    "PitchSatisfactionScore",
    "OwnCar",
    "NumberOfChildrenVisiting",
    "MonthlyIncome",
]
TARGET = "ProdTaken"


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERICAL_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )


def load_datasets():
    if os.path.exists(TRAIN_FILE) and os.path.exists(TEST_FILE):
        train_df = pd.read_csv(TRAIN_FILE)
        test_df = pd.read_csv(TEST_FILE)
    else:
        token = os.environ.get("HF_TOKEN")
        train_path = hf_hub_download(
            repo_id=DATASET_REPO,
            filename="train.csv",
            repo_type="dataset",
            token=token,
        )
        test_path = hf_hub_download(
            repo_id=DATASET_REPO,
            filename="test.csv",
            repo_type="dataset",
            token=token,
        )
        train_df = pd.read_csv(train_path)
        test_df = pd.read_csv(test_path)
    return train_df, test_df


def train_and_register():
    train_df, test_df = load_datasets()
    X_train = train_df.drop(columns=[TARGET])
    y_train = train_df[TARGET]
    X_test = test_df.drop(columns=[TARGET])
    y_test = test_df[TARGET]

    preprocessor = build_preprocessor()
    os.makedirs(MODEL_DIR, exist_ok=True)
    mlflow.set_experiment("Tourism_Package_Prediction")

    models = {
        "RandomForest": (
            RandomForestClassifier(random_state=RANDOM_STATE, class_weight="balanced"),
            {
                "classifier__n_estimators": [100, 200],
                "classifier__max_depth": [10, 20, None],
                "classifier__min_samples_split": [2, 5],
            },
        ),
        "GradientBoosting": (
            GradientBoostingClassifier(random_state=RANDOM_STATE),
            {
                "classifier__n_estimators": [100, 200],
                "classifier__learning_rate": [0.05, 0.1],
                "classifier__max_depth": [3, 5],
            },
        ),
    }

    best_model = None
    best_f1 = -1.0
    best_name = None
    best_params = None

    for model_name, (estimator, param_grid) in models.items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("classifier", estimator),
            ]
        )

        with mlflow.start_run(run_name=model_name):
            grid_search = GridSearchCV(
                pipeline,
                param_grid,
                cv=5,
                scoring="f1",
                n_jobs=-1,
            )
            grid_search.fit(X_train, y_train)
            y_pred = grid_search.predict(X_test)
            y_prob = grid_search.predict_proba(X_test)[:, 1]

            metrics = {
                "accuracy": accuracy_score(y_test, y_pred),
                "precision": precision_score(y_test, y_pred),
                "recall": recall_score(y_test, y_pred),
                "f1_score": f1_score(y_test, y_pred),
                "roc_auc": roc_auc_score(y_test, y_prob),
            }

            mlflow.log_params(grid_search.best_params_)
            mlflow.log_metrics(metrics)
            mlflow.sklearn.log_model(grid_search.best_estimator_, artifact_path="model")

            print(f"\n{model_name} - Best Params: {grid_search.best_params_}")
            print(f"Metrics: {metrics}")
            print(classification_report(y_test, y_pred))

            if metrics["f1_score"] > best_f1:
                best_f1 = metrics["f1_score"]
                best_model = grid_search.best_estimator_
                best_name = model_name
                best_params = grid_search.best_params_

    print(f"\nBest model: {best_name} (F1={best_f1:.4f})")
    print(f"Best parameters: {best_params}")

    with open(MODEL_FILE, "wb") as f:
        pickle.dump(best_model, f)

    feature_names = NUMERICAL_FEATURES + CATEGORICAL_FEATURES
    with open(FEATURE_NAMES_FILE, "wb") as f:
        pickle.dump(feature_names, f)

    with open(PREPROCESSOR_FILE, "wb") as f:
        pickle.dump(best_model.named_steps["preprocessor"], f)

    token = os.environ.get("HF_TOKEN")
    if token:
        api = HfApi(token=token)
        create_repo(repo_id=MODEL_REPO, repo_type="model", exist_ok=True)
        for local_file, remote_name in [
            (MODEL_FILE, "best_model.pkl"),
            (FEATURE_NAMES_FILE, "feature_names.pkl"),
            (PREPROCESSOR_FILE, "preprocessor.pkl"),
        ]:
            api.upload_file(
                path_or_fileobj=local_file,
                path_in_repo=remote_name,
                repo_id=MODEL_REPO,
                repo_type="model",
                commit_message=f"Upload {remote_name}",
            )
        print(f"Model registered at https://huggingface.co/{MODEL_REPO}")
    else:
        print("HF_TOKEN not set — model saved locally only.")

    return best_model, best_name, best_f1


if __name__ == "__main__":
    train_and_register()
