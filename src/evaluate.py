"""
Evaluate model performance with detailed metrics and visualizations.

Usage:
    python src/evaluate.py                                   # defaults
    python src/evaluate.py --model models/best_model_kickoff_legends_4.joblib --release-date 2020-01-15 --target "KICKOFF LEGENDS 4"
"""
import argparse
import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    f1_score, precision_score, recall_score,
    classification_report, confusion_matrix,
    roc_curve, auc, precision_recall_curve
)
from sklearn.model_selection import train_test_split
import joblib
from feature_engineering import FeatureEngineer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate model performance with detailed metrics and visualizations."
    )
    parser.add_argument(
        "--model",
        type=str,
        default="models/best_model_kickoff_legends_5.joblib",
        help="Path to the trained .joblib model file.",
    )
    parser.add_argument(
        "--release-date",
        type=str,
        default="2021-03-18",
        help="ISO-formatted release date of the target game.",
    )
    parser.add_argument(
        "--target",
        type=str,
        default="KICKOFF LEGENDS 5",
        help="Name of the target game to evaluate predictions for.",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data",
        help="Directory containing the raw CSV data files.",
    )
    return parser.parse_args()


def plot_roc_curve(y_true, y_proba, target_name, output_dir):
    """Generate and save ROC curve with AUC score."""
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    roc_auc = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(fpr, tpr, color="#2c7fb8", lw=2, label=f"Model (AUC = {roc_auc:.3f})")
    ax.plot([0, 1], [0, 1], color="gray", lw=1, linestyle="--", label="Random")
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title(f"ROC Curve — {target_name} Purchase Prediction", fontsize=14)
    ax.legend(loc="lower right", fontsize=11)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.02])
    plt.tight_layout()

    path = os.path.join(output_dir, f"roc_curve_{target_name.replace(' ', '_').lower()}.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"       Saved: {path}")
    return roc_auc


def plot_precision_recall_curve(y_true, y_proba, target_name, output_dir):
    """Generate and save precision-recall curve."""
    precision_vals, recall_vals, _ = precision_recall_curve(y_true, y_proba)
    pr_auc = auc(recall_vals, precision_vals)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(recall_vals, precision_vals, color="#e6550d", lw=2, label=f"PR Curve (AUC = {pr_auc:.3f})")
    ax.set_xlabel("Recall", fontsize=12)
    ax.set_ylabel("Precision", fontsize=12)
    ax.set_title(f"Precision-Recall Curve — {target_name}", fontsize=14)
    ax.legend(loc="lower left", fontsize=11)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.02])
    plt.tight_layout()

    path = os.path.join(output_dir, f"pr_curve_{target_name.replace(' ', '_').lower()}.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"       Saved: {path}")


def plot_confusion_matrix(y_true, y_pred, target_name, output_dir):
    """Generate and save confusion matrix heatmap."""
    cm = confusion_matrix(y_true, y_pred)

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax)

    labels = ["No Purchase", f"Purchased {target_name}"]
    tick_marks = [0, 1]
    ax.set_xticks(tick_marks)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_yticks(tick_marks)
    ax.set_yticklabels(labels, fontsize=10)

    # Annotate cells with counts
    thresh = cm.max() / 2.0
    for i in range(2):
        for j in range(2):
            ax.text(
                j, i, f"{cm[i, j]:,}",
                ha="center", va="center", fontsize=14, fontweight="bold",
                color="white" if cm[i, j] > thresh else "black",
            )

    ax.set_ylabel("Actual", fontsize=12)
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_title(f"Confusion Matrix — {target_name}", fontsize=14)
    plt.tight_layout()

    path = os.path.join(output_dir, f"confusion_matrix_{target_name.replace(' ', '_').lower()}.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"       Saved: {path}")


def plot_feature_importance(model, feature_names, target_name, output_dir, top_n=15):
    """Generate and save feature importance bar chart (top N features)."""
    importances = model.feature_importances_
    feat_imp = pd.Series(importances, index=feature_names).sort_values(ascending=False)
    top_features = feat_imp.head(top_n)

    fig, ax = plt.subplots(figsize=(10, 6))
    top_features.sort_values().plot(kind="barh", ax=ax, color="#2c7fb8", edgecolor="white")
    ax.set_xlabel("Feature Importance", fontsize=12)
    ax.set_title(f"Top {top_n} Features — {target_name}", fontsize=14)
    ax.tick_params(axis="y", labelsize=11)
    plt.tight_layout()

    path = os.path.join(output_dir, f"feature_importance_{target_name.replace(' ', '_').lower()}.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"       Saved: {path}")


def threshold_analysis(y_true, y_proba):
    """Print F1, precision, and recall at various thresholds."""
    thresholds = [0.3, 0.4, 0.5, 0.6, 0.7]

    print()
    print("=" * 65)
    print("  Threshold Analysis")
    print("=" * 65)
    print(f"  {'Threshold':>10} {'F1':>8} {'Precision':>10} {'Recall':>8} {'Predicted+':>12}")
    print("-" * 65)

    for t in thresholds:
        y_pred_t = (y_proba >= t).astype(int)
        n_positive = int(y_pred_t.sum())

        # Guard against edge cases where a class is missing
        if n_positive == 0 or n_positive == len(y_pred_t):
            f1 = 0.0
            prec = 0.0
            rec = 0.0
        else:
            f1 = f1_score(y_true, y_pred_t, zero_division=0)
            prec = precision_score(y_true, y_pred_t, zero_division=0)
            rec = recall_score(y_true, y_pred_t, zero_division=0)

        print(f"  {t:>10.1f} {f1:>8.4f} {prec:>10.4f} {rec:>8.4f} {n_positive:>12,}")

    print("=" * 65)


def main() -> None:
    args = parse_args()
    output_dir = "models"
    os.makedirs(output_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Load model
    # ------------------------------------------------------------------
    print(f"[1/6] Loading model from {args.model} ...")
    if not os.path.exists(args.model):
        print(f"ERROR: Model file not found: {args.model}")
        sys.exit(1)
    model = joblib.load(args.model)
    print(f"       Model type: {type(model).__name__}")

    # ------------------------------------------------------------------
    # 2. Build features with target labels
    # ------------------------------------------------------------------
    print(f"[2/6] Building features (release={args.release_date}, target={args.target}) ...")
    fe = FeatureEngineer(data_dir=args.data_dir)
    df = fe.build_features(release_date=args.release_date, target_game=args.target)

    feature_cols = [c for c in df.columns if c not in ("user_id", "y")]
    X = df[feature_cols]
    y = df["y"]

    print(f"       Total samples: {len(X):,}")
    print(f"       Positive rate: {y.mean():.2%}")
    print(f"       Features: {feature_cols}")

    # ------------------------------------------------------------------
    # 3. Train/test split (same as training: 80/20, stratified)
    # ------------------------------------------------------------------
    print("[3/6] Splitting data (80/20, random_state=42, stratified) ...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"       Train: {len(X_train):,} samples ({y_train.mean():.2%} positive)")
    print(f"       Test:  {len(X_test):,} samples ({y_test.mean():.2%} positive)")

    # ------------------------------------------------------------------
    # 4. Generate predictions on test set
    # ------------------------------------------------------------------
    print("[4/6] Generating predictions on test set ...")
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    # ------------------------------------------------------------------
    # 5. Classification report
    # ------------------------------------------------------------------
    print()
    print("=" * 60)
    print(f"  Classification Report — {args.target}")
    print("=" * 60)
    print(classification_report(
        y_test, y_pred,
        target_names=["No Purchase", f"Purchased {args.target}"]
    ))

    # ------------------------------------------------------------------
    # 6. Generate and save plots
    # ------------------------------------------------------------------
    print("[5/6] Generating plots ...")
    roc_auc_val = plot_roc_curve(y_test, y_proba, args.target, output_dir)
    plot_precision_recall_curve(y_test, y_proba, args.target, output_dir)
    plot_confusion_matrix(y_test, y_pred, args.target, output_dir)
    plot_feature_importance(model, feature_cols, args.target, output_dir)

    # SHAP explainability (optional — degrades gracefully if shap is missing)
    try:
        import shap

        print("       Generating SHAP summary plot ...")
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_test)

        # For binary classifiers shap_values may be a list [class_0, class_1]
        if isinstance(shap_values, list):
            shap_values = shap_values[1]

        fig, ax = plt.subplots(figsize=(10, 8))
        shap.summary_plot(shap_values, X_test, show=False)
        shap_path = os.path.join(
            output_dir,
            f"shap_summary_{args.target.replace(' ', '_').lower()}.png",
        )
        plt.tight_layout()
        plt.savefig(shap_path, dpi=150, bbox_inches="tight")
        plt.close("all")
        print(f"       Saved: {shap_path}")
    except ImportError:
        print("       [SKIP] shap not installed — skipping SHAP summary plot.")
    except Exception as exc:
        print(f"       [WARN] SHAP plot failed: {exc}")

    # ------------------------------------------------------------------
    # 7. Summary
    # ------------------------------------------------------------------
    f1 = f1_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)

    print()
    print("=" * 60)
    print(f"  Evaluation Summary — {args.target}")
    print("=" * 60)
    print(f"  F1 Score:       {f1:.4f}")
    print(f"  Precision:      {prec:.4f}")
    print(f"  Recall:         {rec:.4f}")
    print(f"  ROC AUC:        {roc_auc_val:.4f}")
    print("=" * 60)

    # ------------------------------------------------------------------
    # 8. Threshold analysis
    # ------------------------------------------------------------------
    print("[6/6] Running threshold analysis ...")
    threshold_analysis(y_test, y_proba)


if __name__ == "__main__":
    main()
