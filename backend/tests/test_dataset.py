"""Tests for Phase 1 Synthetic Dataset Generation."""

import os
import pandas as pd
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.metrics.pairwise import cosine_similarity

EXPECTED_CATEGORIES = {
    "Database",
    "Network",
    "Access and Authentication",
    "Application Errors",
    "Server and Infrastructure",
    "Performance Issues",
}


@pytest.fixture(scope="module")
def data_paths():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(base_dir, "data")
    train_path = os.path.join(data_dir, "tickets_train.csv")
    test_path = os.path.join(data_dir, "tickets_test.csv")
    report_path = os.path.join(data_dir, "dataset_report.txt")
    return train_path, test_path, report_path


def test_dataset_files_exist(data_paths):
    """Ensure train, test, and report files exist on disk."""
    train_path, test_path, report_path = data_paths
    assert os.path.exists(train_path), f"Train dataset missing: {train_path}"
    assert os.path.exists(test_path), f"Test dataset missing: {test_path}"
    assert os.path.exists(report_path), f"Dataset report missing: {report_path}"


def test_dataset_schema_and_categories(data_paths):
    """Ensure columns and expected categories match specifications."""
    train_path, test_path, _ = data_paths
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    expected_cols = {"title", "description", "error_message", "category"}
    assert expected_cols.issubset(set(train_df.columns))
    assert expected_cols.issubset(set(test_df.columns))

    train_cats = set(train_df["category"].unique())
    test_cats = set(test_df["category"].unique())
    assert train_cats == EXPECTED_CATEGORIES
    assert test_cats == EXPECTED_CATEGORIES

    # Ensure no empty titles or descriptions
    assert train_df["title"].str.strip().str.len().min() > 0
    assert train_df["description"].str.strip().str.len().min() > 0
    assert test_df["title"].str.strip().str.len().min() > 0
    assert test_df["description"].str.strip().str.len().min() > 0


def test_no_exact_duplicates_between_train_and_test(data_paths):
    """Ensure exact overlap between train and test is strictly 0."""
    train_path, test_path, _ = data_paths
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    train_texts = (
        train_df["title"].str.lower().str.strip()
        + " "
        + train_df["description"].str.lower().str.strip()
        + " "
        + train_df["error_message"].fillna("").str.lower().str.strip()
    )
    test_texts = (
        test_df["title"].str.lower().str.strip()
        + " "
        + test_df["description"].str.lower().str.strip()
        + " "
        + test_df["error_message"].fillna("").str.lower().str.strip()
    )

    overlap = train_texts.isin(set(test_texts)).sum()
    assert overlap == 0, f"Found {overlap} exact overlapping text rows between train and test"


def test_near_duplicate_filter_enforced(data_paths):
    """Verify that no train row has cosine similarity >= 0.85 to any test row."""
    train_path, test_path, _ = data_paths
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    train_text = train_df["title"] + " " + train_df["description"] + " " + train_df["error_message"].fillna("")
    test_text = test_df["title"] + " " + test_df["description"] + " " + test_df["error_message"].fillna("")

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    all_texts = pd.concat([train_text, test_text], ignore_index=True)
    vectorizer.fit(all_texts)

    train_mat = vectorizer.transform(train_text)
    test_mat = vectorizer.transform(test_text)

    sim_matrix = cosine_similarity(train_mat, test_mat)
    max_sim = float(sim_matrix.max())
    assert max_sim < 0.85, f"Found train row with cosine similarity {max_sim:.4f} >= 0.85 to test set"


def test_sanity_benchmark_difficulty(data_paths):
    """Ensure classifier accuracy is realistic: between 80% and 98%, strictly below 100%."""
    train_path, test_path, _ = data_paths
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    train_text = train_df["title"] + " " + train_df["description"] + " " + train_df["error_message"].fillna("")
    test_text = test_df["title"] + " " + test_df["description"] + " " + test_df["error_message"].fillna("")

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    X_train = vectorizer.fit_transform(train_text)
    X_test = vectorizer.transform(test_text)

    clf = LogisticRegression(max_iter=1000, random_state=42)
    clf.fit(X_train, train_df["category"])
    preds = clf.predict(X_test)

    acc = float(accuracy_score(test_df["category"], preds))
    assert 0.80 <= acc < 0.99, f"Benchmark accuracy {acc * 100:.2f}% out of realistic range (80% - 99%)"


def test_dataset_report_disclaimer(data_paths):
    """Ensure dataset_report.txt has explicit synthetic disclaimer."""
    _, _, report_path = data_paths
    with open(report_path, "r", encoding="utf-8") as f:
        content = f.read()

    assert "SYNTHETIC" in content
    assert "Exact train/test overlap count: 0" in content
