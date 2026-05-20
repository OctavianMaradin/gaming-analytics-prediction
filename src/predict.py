"""
Generate purchase predictions for upcoming game release.

Usage:
    python src/predict.py                                    # defaults
    python src/predict.py --model models/best_model_kickoff_legends_5.joblib --release-date 2022-03-20 --target "KICKOFF LEGENDS 6"
"""
import argparse
import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import pandas as pd
import numpy as np
import joblib
from feature_engineering import FeatureEngineer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate purchase predictions for an upcoming game release."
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
        help="ISO-formatted release date of the target game (e.g. 2021-03-18).",
    )
    parser.add_argument(
        "--target",
        type=str,
        default="KICKOFF LEGENDS 5",
        help="Name of the target game to predict purchases for.",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data",
        help="Directory containing the raw CSV data files.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output CSV path. Defaults to data/predictions_{target}.csv.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Resolve default output path
    target_slug = args.target.replace(" ", "_").lower()
    output_path = args.output or f"data/predictions_{target_slug}.csv"

    # ------------------------------------------------------------------
    # 1. Load trained model
    # ------------------------------------------------------------------
    print(f"[1/5] Loading model from {args.model} ...")
    if not os.path.exists(args.model):
        print(f"ERROR: Model file not found: {args.model}")
        sys.exit(1)
    model = joblib.load(args.model)
    print(f"       Model type: {type(model).__name__}")

    # ------------------------------------------------------------------
    # 2. Build features for the target release
    # ------------------------------------------------------------------
    print(f"[2/5] Building features (release={args.release_date}, target={args.target}) ...")
    fe = FeatureEngineer(data_dir=args.data_dir)
    df = fe.build_features(release_date=args.release_date, target_game=args.target)

    player_ids = df["user_id"]
    X = df.drop(columns=["user_id", "y"])

    print(f"       Players to score: {len(X):,}")
    print(f"       Features: {list(X.columns)}")

    # ------------------------------------------------------------------
    # 3. Generate predictions
    # ------------------------------------------------------------------
    print("[3/5] Generating predictions ...")
    predicted_class = model.predict(X)
    predicted_proba = model.predict_proba(X)[:, 1]

    # ------------------------------------------------------------------
    # 4. Build output DataFrame
    # ------------------------------------------------------------------
    print("[4/5] Building output DataFrame ...")
    results = pd.DataFrame({
        "user_id": player_ids.values,
        "predicted_buyer": predicted_class.astype(bool),
        "purchase_probability": np.round(predicted_proba, 6),
    })

    # Sort by probability descending
    results = results.sort_values("purchase_probability", ascending=False).reset_index(drop=True)

    # ------------------------------------------------------------------
    # 5. Summary statistics
    # ------------------------------------------------------------------
    total_players = len(results)
    predicted_buyers = int(results["predicted_buyer"].sum())
    mean_prob = results["purchase_probability"].mean()
    median_prob = results["purchase_probability"].median()

    print()
    print("=" * 60)
    print(f"  Prediction Summary — {args.target}")
    print("=" * 60)
    print(f"  Total players scored:    {total_players:>8,}")
    print(f"  Predicted buyers:        {predicted_buyers:>8,} ({predicted_buyers / total_players:.1%})")
    print(f"  Mean probability:        {mean_prob:>8.4f}")
    print(f"  Median probability:      {median_prob:>8.4f}")
    print(f"  Min probability:         {results['purchase_probability'].min():>8.4f}")
    print(f"  Max probability:         {results['purchase_probability'].max():>8.4f}")
    print("=" * 60)

    # ------------------------------------------------------------------
    # 6. Save to CSV
    # ------------------------------------------------------------------
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    results.to_csv(output_path, index=False)
    print(f"\n[5/5] Predictions saved to {output_path}")

    # ------------------------------------------------------------------
    # 7. Show top 20 highest-probability players
    # ------------------------------------------------------------------
    print(f"\nTop 20 highest-probability players:")
    print("-" * 70)
    print(f"  {'Rank':<6} {'Player ID':<44} {'Prob':>8} {'Buyer':>6}")
    print("-" * 70)
    for rank, (_, row) in enumerate(results.head(20).iterrows(), start=1):
        print(
            f"  {rank:<6} {row['user_id']:<44} {row['purchase_probability']:>8.4f} "
            f"{'Yes' if row['predicted_buyer'] else 'No':>6}"
        )
    print("-" * 70)


if __name__ == "__main__":
    main()
