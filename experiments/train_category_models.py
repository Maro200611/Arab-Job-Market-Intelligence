"""Leakage-aware model comparison for JobPulse job-category classification.

Run from repository root:
    python experiments/train_category_models.py

Uses the committed processed dashboard_jobs.csv and job_skills.csv.
The holdout split is stratified and kept out of hyperparameter selection.
This script reports measured scores; it does not promise a target accuracy.
"""
from __future__ import annotations

from pathlib import Path
import json

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, classification_report,
    confusion_matrix, f1_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
OUT = ROOT / "experiments" / "outputs"
OUT.mkdir(parents=True, exist_ok=True)

CLASSES = [
    "IT/Software Development",
    "Marketing",
    "Creative/Design",
    "Customer Service/Support",
    "Sales/Retail/Business Development",
    "Engineering",
    "Project/Program Management",
]


def load_dataset() -> pd.DataFrame:
    jobs = pd.read_csv(DATA / "dashboard_jobs.csv")
    skills = pd.read_csv(DATA / "job_skills.csv")
    skills = skills.loc[~skills["is_generic"].astype(str).str.lower().isin(["true", "1"])]
    skills["skill"] = skills["skill"].fillna("").astype(str).str.strip()
    skill_text = (
        skills.loc[skills["skill"] != ""]
        .groupby("job_id")["skill"]
        .agg(lambda values: " ".join(sorted(set(values))))
        .rename("skill_text")
    )
    df = jobs.merge(skill_text, on="job_id", how="left")
    df["skill_text"] = df["skill_text"].fillna("")
    df["job_title"] = df["job_title"].fillna("")
    df["city"] = df["city"].fillna("Unknown")
    df["career_level"] = df["career_level"].fillna("Unknown")
    df["exp_min"] = pd.to_numeric(df["exp_min"], errors="coerce")
    df = df[df["job_category1"].isin(CLASSES)].copy()
    # Remove exact duplicate records before splitting. Keep one row per job ID.
    df = df.drop_duplicates("job_id")
    df["job_title"] = df["job_title"].astype(str).str.strip()
    return df.reset_index(drop=True)


def main() -> None:
    df = load_dataset()
    if df["job_category1"].nunique() != len(CLASSES):
        raise ValueError("Not all seven target categories are present in the dataset.")
    X = df[["job_title", "skill_text", "city", "career_level", "exp_min"]]
    y = df["job_category1"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    features = ColumnTransformer(
        transformers=[
            ("title_word", TfidfVectorizer(
                lowercase=True, strip_accents="unicode", ngram_range=(1, 2),
                min_df=2, sublinear_tf=True, max_features=60_000
            ), "job_title"),
            ("title_char", TfidfVectorizer(
                analyzer="char_wb", lowercase=True, ngram_range=(3, 5),
                min_df=2, sublinear_tf=True, max_features=80_000
            ), "job_title"),
            ("skills_word", TfidfVectorizer(
                lowercase=True, strip_accents="unicode", ngram_range=(1, 2),
                min_df=2, sublinear_tf=True, max_features=120_000
            ), "skill_text"),
            ("skills_char", TfidfVectorizer(
                analyzer="char_wb", lowercase=True, ngram_range=(3, 5),
                min_df=2, sublinear_tf=True, max_features=80_000
            ), "skill_text"),
            ("city", OneHotEncoder(handle_unknown="ignore"), ["city"]),
            ("level", OneHotEncoder(handle_unknown="ignore"), ["career_level"]),
            ("experience", Pipeline([
                ("impute", SimpleImputer(strategy="median", add_indicator=True)),
                ("scale", StandardScaler(with_mean=False)),
            ]), ["exp_min"]),
        ],
        remainder="drop",
    )

    pipeline = Pipeline([
        ("features", features),
        ("classifier", LinearSVC(class_weight="balanced", random_state=42, max_iter=20000)),
    ])

    min_class_count = int(y_train.value_counts().min())
    n_splits = min(5, min_class_count)
    if n_splits < 2:
        raise ValueError("At least two training examples per class are required for stratified CV.")
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    param_grid = [
        {
            "classifier": [LinearSVC(class_weight="balanced", random_state=42)],
            "classifier__C": [0.03, 0.1, 0.3, 1.0, 3.0, 10.0],
        },
        {
            "classifier": [LogisticRegression(class_weight="balanced", max_iter=4000, solver="lbfgs")],
            "classifier__C": [0.03, 0.1, 0.3, 1.0, 3.0, 10.0],
        },
    ]
    search = GridSearchCV(
        pipeline,
        param_grid=param_grid,
        scoring={"macro_f1": "f1_macro", "accuracy": "accuracy"},
        refit="macro_f1",
        cv=cv,
        n_jobs=-1,
        verbose=1,
        return_train_score=False,
    )
    search.fit(X_train, y_train)
    predictions = search.predict(X_test)

    # A separate temporal holdout mirrors the historical evaluation:
    # train on 2014–2015 and evaluate on 2016. Do not use it for tuning.
    temporal_train = df["year"].between(2014, 2015)
    temporal_test = df["year"].eq(2016)
    temporal_metrics = {}
    temporal_train_class_counts = y.loc[temporal_train].value_counts()
    temporal_test_classes = set(y.loc[temporal_test].unique())
    if (
        temporal_train.sum()
        and temporal_test.sum()
        and set(temporal_train_class_counts.index) == set(CLASSES)
        and temporal_test_classes == set(CLASSES)
        and int(temporal_train_class_counts.min()) >= 2
    ):
        # Tune again using only pre-2016 records. The 2016 holdout is not used
        # during either vectorizer fitting or hyperparameter selection.
        temporal_folds = min(5, int(temporal_train_class_counts.min()))
        temporal_cv = StratifiedKFold(n_splits=temporal_folds, shuffle=True, random_state=42)
        temporal_search = GridSearchCV(
            pipeline,
            param_grid=param_grid,
            scoring="f1_macro",
            refit=True,
            cv=temporal_cv,
            n_jobs=-1,
            verbose=0,
        )
        temporal_search.fit(X.loc[temporal_train], y.loc[temporal_train])
        temporal_pred = temporal_search.predict(X.loc[temporal_test])
        temporal_metrics = {
            "temporal_train_rows": int(temporal_train.sum()),
            "temporal_cv_folds": int(temporal_folds),
            "temporal_test_rows": int(temporal_test.sum()),
            "temporal_best_params": {k: (type(v).__name__ if k == "classifier" else v) for k, v in temporal_search.best_params_.items()},
            "temporal_cv_macro_f1": float(temporal_search.best_score_),
            "temporal_accuracy": float(accuracy_score(y.loc[temporal_test], temporal_pred)),
            "temporal_macro_f1": float(f1_score(y.loc[temporal_test], temporal_pred, average="macro")),
        }

    elif temporal_train.sum() and temporal_test.sum():
        temporal_metrics = {
            "status": "Not computed: one or more target classes are missing or too rare in the temporal split."
        }

    metrics = {
        "rows": int(len(df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "classes": sorted(y.unique().tolist()),
        "best_params": {k: (type(v).__name__ if k == "classifier" else v) for k, v in search.best_params_.items()},
        "cv_folds": int(n_splits),
        "best_cv_macro_f1": float(search.best_score_),
        "best_model": type(search.best_estimator_.named_steps["classifier"]).__name__,
        "holdout_accuracy": float(accuracy_score(y_test, predictions)),
        "holdout_macro_f1": float(f1_score(y_test, predictions, average="macro")),
        "holdout_weighted_f1": float(f1_score(y_test, predictions, average="weighted")),
        "holdout_balanced_accuracy": float(balanced_accuracy_score(y_test, predictions)),
        "temporal_evaluation": temporal_metrics,
    }
    print(json.dumps(metrics, indent=2))
    print("\nPer-class report:\n", classification_report(y_test, predictions, zero_division=0))
    pd.DataFrame(
        confusion_matrix(y_test, predictions, labels=CLASSES),
        index=CLASSES, columns=CLASSES
    ).to_csv(OUT / "confusion_matrix.csv")
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    pd.DataFrame({
        "job_id": df.loc[X_test.index, "job_id"],
        "actual": y_test,
        "predicted": predictions,
    }).to_csv(OUT / "holdout_predictions.csv", index=False)


if __name__ == "__main__":
    main()
