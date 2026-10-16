"""Training pipeline and serialization for ticket classification."""

import json
import os
import platform
import sys
from datetime import datetime, timezone
from typing import Any, Dict

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from app.ml.evaluate import evaluate_classifier, get_misclassifications
from app.ml.text import build_ticket_text


def create_classifier_pipeline(algorithm: str = "logistic_regression") -> Pipeline:
    """Instantiate a text classification pipeline.

    Args:
        algorithm: 'logistic_regression' (active) or 'linear_svm' (comparison).

    Returns:
        Configured scikit-learn Pipeline.
    """
    tfidf = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2,
        sublinear_tf=True,
    )

    if algorithm == "logistic_regression":
        # Logistic Regression is selected in advance because its sigmoid/softmax
        # formulation outputs calibrated class probabilities necessary for confidence
        # scoring and ranking the top-3 most likely categories.
        classifier = LogisticRegression(
            max_iter=1000,
            random_state=42,
        )
    elif algorithm == "linear_svm":
        classifier = LinearSVC(
            random_state=42,
            max_iter=2000,
        )
    else:
        raise ValueError(f"Unknown classifier algorithm: {algorithm}")

    return Pipeline([("tfidf", tfidf), ("classifier", classifier)])


def train_baseline(data_dir: str, active_dir: str, version: str = "v1") -> Dict[str, Any]:
    """Train the active Logistic Regression model and comparison SVM on synthetic dataset.

    Args:
        data_dir: Path to directory containing tickets_train.csv and tickets_test.csv.
        active_dir: Target directory for active model artifacts (e.g. models/active).
        version: Semantic model version tag (default: 'v1').

    Returns:
        Dictionary summarizing training results, metrics, and artifact paths.
    """
    train_path = os.path.join(data_dir, "tickets_train.csv")
    test_path = os.path.join(data_dir, "tickets_test.csv")

    if not os.path.exists(train_path) or not os.path.exists(test_path):
        raise FileNotFoundError(
            f"Training data not found in {data_dir}. Expected tickets_train.csv and tickets_test.csv."
        )

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    X_train = [
        build_ticket_text(row["title"], row["description"], row.get("error_message"))
        for _, row in train_df.iterrows()
    ]
    y_train = train_df["category"].tolist()

    X_test = [
        build_ticket_text(row["title"], row["description"], row.get("error_message"))
        for _, row in test_df.iterrows()
    ]
    y_test = test_df["category"].tolist()

    # 1. Train Active Model (Logistic Regression)
    active_pipeline = create_classifier_pipeline("logistic_regression")
    active_pipeline.fit(X_train, y_train)
    active_metrics = evaluate_classifier(active_pipeline, X_test, y_test)
    sample_mistakes = get_misclassifications(active_pipeline, X_test, y_test, max_examples=8)

    # 2. Train Comparison Model (Linear SVM) for benchmark reference
    svm_pipeline = create_classifier_pipeline("linear_svm")
    svm_pipeline.fit(X_train, y_train)
    svm_metrics = evaluate_classifier(svm_pipeline, X_test, y_test)

    # Ensure output directory exists
    os.makedirs(active_dir, exist_ok=True)

    trained_at = datetime.now(timezone.utc).isoformat()

    # 3. Prepare metadata.json
    metadata = {
        "version": version,
        "trained_at": trained_at,
        "n_train": len(train_df),
        "n_test": len(test_df),
        "n_feedback": 0,
        "active_algorithm": "LogisticRegression(ngram_range=(1,2), min_df=2, sublinear_tf=True)",
        "comparison_algorithm": "LinearSVC(ngram_range=(1,2), min_df=2, sublinear_tf=True)",
        "selection_rationale": "Logistic Regression chosen in advance for calibrated probability estimates (confidence scores and top-3 distribution). Linear SVM is comparison only.",
        "library_versions": {
            "python": sys.version.split()[0],
            "scikit_learn": sklearn.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "joblib": joblib.__version__,
            "platform": platform.platform(),
        },
    }

    # 4. Prepare metrics.json
    metrics_payload = {
        "disclaimer": "SYNTHETIC data; not real-world performance.",
        "version": version,
        "evaluated_at": trained_at,
        "active_model": active_metrics,
        "comparison_model": {
            "algorithm": "LinearSVC",
            "accuracy": svm_metrics["accuracy"],
            "macro_f1": svm_metrics["macro_f1"],
            "macro_precision": svm_metrics["macro_precision"],
            "macro_recall": svm_metrics["macro_recall"],
            "per_category": svm_metrics["per_category"],
        },
        "sample_mistakes": sample_mistakes,
    }

    metadata_path = os.path.join(active_dir, "metadata.json")
    metrics_path = os.path.join(active_dir, "metrics.json")
    model_path = os.path.join(active_dir, "model.joblib")

    # Write metadata and metrics FIRST
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    # Write model.joblib LAST so that its modification timestamp reflects final readiness
    joblib.dump(active_pipeline, model_path)

    return {
        "metadata": metadata,
        "metrics": metrics_payload,
        "model_path": model_path,
        "metrics_path": metrics_path,
        "metadata_path": metadata_path,
    }


def main() -> None:
    backend_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    data_dir = os.path.join(backend_dir, "data")
    active_dir = os.path.join(backend_dir, "models", "active")

    print("================================================================================")
    print("AI SUPPORT COPILOT - BASELINE MODEL TRAINING")
    print("================================================================================")
    print(f"Data Source:       {data_dir}")
    print(f"Artifact Target:   {active_dir}")
    print(f"Active Algorithm:  Logistic Regression (Calibrated Probabilities)")
    print(f"Comparison:        Linear Support Vector Classifier (LinearSVC)")
    print("--------------------------------------------------------------------------------")

    results = train_baseline(data_dir=data_dir, active_dir=active_dir, version="v1")
    act_metrics = results["metrics"]["active_model"]
    cmp_metrics = results["metrics"]["comparison_model"]
    labels = act_metrics["labels"]

    print("\n[ACTIVE MODEL: Logistic Regression Results]")
    print(f"  Accuracy:         {act_metrics['accuracy'] * 100:.2f}%")
    print(f"  Macro F1:         {act_metrics['macro_f1']:.4f}")
    print(f"  Macro Precision:  {act_metrics['macro_precision']:.4f}")
    print(f"  Macro Recall:     {act_metrics['macro_recall']:.4f}")

    print("\n[PER-CATEGORY BREAKDOWN - ACTIVE MODEL]")
    header = f"{'Category':28s} {'Precision':>10s} {'Recall':>10s} {'F1-Score':>10s} {'Support':>10s}"
    print(header)
    print("-" * len(header))
    for cat in labels:
        stat = act_metrics["per_category"][cat]
        print(f"{cat:28s} {stat['precision']:10.4f} {stat['recall']:10.4f} {stat['f1']:10.4f} {stat['support']:10d}")

    print("\n[CONFUSION MATRIX (Rows: True, Columns: Predicted)]")
    print("Labels: " + ", ".join(f"[{i}] {cat}" for i, cat in enumerate(labels)))
    cm = act_metrics["confusion_matrix"]
    col_headers = "".join(f"{f'[{i}]':>8s}" for i in range(len(labels)))
    print(f"{'True Label':28s}{col_headers}")
    for i, row in enumerate(cm):
        row_str = "".join(f"{val:8d}" for val in row)
        print(f"[{i}] {labels[i]:24s}{row_str}")

    print("\n[COMPARISON MODEL: LinearSVC]")
    print(f"  Accuracy:         {cmp_metrics['accuracy'] * 100:.2f}%")
    print(f"  Macro F1:         {cmp_metrics['macro_f1']:.4f}")

    print("\n[SAMPLE MISCLASSIFICATIONS (Error Analysis)]")
    mistakes = results["metrics"]["sample_mistakes"]
    if not mistakes:
        print("  None observed on test split.")
    else:
        for idx, m in enumerate(mistakes[:4], 1):
            print(f"  Mistake #{idx}:")
            print(f"    Snippet:    {m['text_snippet']}")
            print(f"    Ground:     {m['true_category']}")
            print(f"    Predicted:  {m['predicted_category']} (Confidence: {m.get('confidence', 'N/A')})")
            if "top3" in m:
                top3_str = ", ".join(f"{p['category']} ({p['probability']*100:.1f}%)" for p in m["top3"])
                print(f"    Top 3:      {top3_str}")

    print("\nArtifacts successfully written to:")
    print(f"  - {results['metadata_path']}")
    print(f"  - {results['metrics_path']}")
    print(f"  - {results['model_path']}")
    print("================================================================================")


if __name__ == "__main__":
    main()
