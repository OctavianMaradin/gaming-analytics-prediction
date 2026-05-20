"""
Train classification model for player purchase prediction.

Usage:
    python src/train_model.py                          # defaults: KICKOFF LEGENDS 5, release 2021-03-18
    python src/train_model.py --target "KICKOFF LEGENDS 4" --release-date "2020-01-15"
"""
import argparse
import logging
import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))

import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import classification_report, f1_score, roc_auc_score
from sklearn.model_selection import cross_val_score, train_test_split
from xgboost import XGBClassifier

from feature_engineering import FeatureEngineer

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a classification model for player purchase prediction."
    )
    parser.add_argument(
        "--target",
        type=str,
        default="KICKOFF LEGENDS 5",
        help="Target game name (default: KICKOFF LEGENDS 5)",
    )
    parser.add_argument(
        "--release-date",
        type=str,
        default="2021-03-18",
        help="Release / cutoff date in YYYY-MM-DD format (default: 2021-03-18)",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=os.path.join(os.path.dirname(__file__), "..", "data"),
        help="Directory containing the CSV data files",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=os.path.join(os.path.dirname(__file__), "..", "models"),
        help="Directory to save the trained model",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Model definitions
# ---------------------------------------------------------------------------
def get_models() -> list[tuple[str, object]]:
    """Return a list of (name, estimator) tuples to evaluate."""
    return [
        (
            "XGBClassifier",
            XGBClassifier(
                learning_rate=0.001,
                max_depth=9,
                min_child_weight=7,
                n_estimators=100,
                subsample=0.45,
                random_state=42,
                verbosity=0,
            ),
        ),
        (
            "ExtraTreesClassifier",
            ExtraTreesClassifier(
                bootstrap=True,
                criterion="entropy",
                max_features=0.95,
                min_samples_leaf=7,
                min_samples_split=7,
                n_estimators=100,
                random_state=42,
            ),
        ),
        (
            "RandomForestClassifier",
            RandomForestClassifier(
                n_estimators=200,
                max_depth=10,
                random_state=42,
            ),
        ),
    ]


# ---------------------------------------------------------------------------
# Training pipeline
# ---------------------------------------------------------------------------
def train_and_evaluate(X_train, X_test, y_train, y_test):
    """Train all candidate models, evaluate, and return the best one."""
    models = get_models()
    results = []

    logger.info("Training %d candidate models ...", len(models))
    print()
    print(f"{'Model':<30s} {'CV F1 (mean +/- std)':>22s} {'Test F1':>10s} {'Test AUC':>10s}")
    print("-" * 75)

    best_cv_f1 = -1.0
    best_model = None
    best_name = None

    for name, model in models:
        t0 = time.time()

        # 5-fold cross-validation on training set
        cv_scores = cross_val_score(
            model, X_train, y_train, cv=5, scoring="f1", n_jobs=-1
        )
        cv_mean = cv_scores.mean()
        cv_std = cv_scores.std()

        # Fit on full training set and evaluate on test set
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_proba = (
            model.predict_proba(X_test)[:, 1]
            if hasattr(model, "predict_proba")
            else model.decision_function(X_test)
        )

        test_f1 = f1_score(y_test, y_pred)
        test_auc = roc_auc_score(y_test, y_proba)

        elapsed = time.time() - t0
        logger.info("%s trained in %.1fs", name, elapsed)

        print(f"{name:<30s} {cv_mean:.4f} +/- {cv_std:.4f}        {test_f1:>10.4f} {test_auc:>10.4f}")

        results.append(
            {
                "name": name,
                "model": model,
                "cv_f1_mean": cv_mean,
                "cv_f1_std": cv_std,
                "test_f1": test_f1,
                "test_auc": test_auc,
            }
        )

        if cv_mean > best_cv_f1:
            best_cv_f1 = cv_mean
            best_model = model
            best_name = name

    print("-" * 75)
    print()
    logger.info("Best model by CV F1: %s (%.4f)", best_name, best_cv_f1)

    return best_name, best_model, results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    args = parse_args()
    target_game = args.target
    release_date = args.release_date
    data_dir = os.path.abspath(args.data_dir)
    output_dir = os.path.abspath(args.output_dir)

    logger.info("Target game   : %s", target_game)
    logger.info("Release date  : %s", release_date)
    logger.info("Data directory: %s", data_dir)
    logger.info("Output dir    : %s", output_dir)

    # ------------------------------------------------------------------
    # 1. Build features
    # ------------------------------------------------------------------
    logger.info("Building features with FeatureEngineer ...")
    fe = FeatureEngineer(data_dir=data_dir)
    df = fe.build_features(release_date=release_date, target_game=target_game)
    y = df["y"]
    X = df.drop(columns=["user_id", "y"])

    logger.info("Feature matrix shape: %s", X.shape)
    logger.info("Target distribution:\n%s", y.value_counts().to_string())

    # ------------------------------------------------------------------
    # 2. Train / test split (stratified to preserve class balance)
    # ------------------------------------------------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    logger.info(
        "Train size: %d | Test size: %d", X_train.shape[0], X_test.shape[0]
    )

    # ------------------------------------------------------------------
    # 3. Train models and select the best
    # ------------------------------------------------------------------
    best_name, best_model, results = train_and_evaluate(
        X_train, X_test, y_train, y_test
    )

    # ------------------------------------------------------------------
    # 4. Full classification report for best model
    # ------------------------------------------------------------------
    y_pred_best = best_model.predict(X_test)
    print(f"Classification report for best model ({best_name}):\n")
    print(classification_report(y_test, y_pred_best))

    # ------------------------------------------------------------------
    # 5. Save the best model
    # ------------------------------------------------------------------
    os.makedirs(output_dir, exist_ok=True)
    model_filename = f"best_model_{target_game.lower().replace(' ', '_')}.joblib"
    model_path = os.path.join(output_dir, model_filename)
    joblib.dump(best_model, model_path)
    print(f"Model saved to {model_path}")
    logger.info("Done.")


if __name__ == "__main__":
    main()
