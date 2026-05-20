"""
Feature engineering module for Gaming Analytics Prediction.

Builds player-level features from raw event data (transactions, sessions,
micro-transaction spend) to predict whether a player will buy the next
title in the Kickoff Legends franchise.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


class FeatureEngineer:
    """Builds player-level features from raw gaming event data."""

    GENRE_COLS = ["Sports", "Shooter", "Action", "Racing"]

    def __init__(self, data_dir: str = "data") -> None:
        """Load raw CSV files from *data_dir*.

        Expected files
        --------------
        - users.csv             (user_id, purchase_date)
        - game_transactions.csv (title, user_id, genre, release_date, transaction_date)
        - sessions.csv          (title, session_date, session_count, user_id)
        - mtx_events.csv        (title, event_date, user_id)
        """
        root = Path(data_dir)

        self.sample = pd.read_csv(root / "users.csv")
        self.purchases = pd.read_csv(root / "game_transactions.csv")
        self.logins = pd.read_csv(root / "sessions.csv")
        self.spend = pd.read_csv(root / "mtx_events.csv")

        self._parse_dates()
        self._reclassify_genres()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _parse_dates(self) -> None:
        """Convert string columns to datetime where appropriate."""
        self.sample["purchase_date"] = pd.to_datetime(
            self.sample["purchase_date"], errors="coerce"
        )
        for col in ("release_date", "transaction_date"):
            self.purchases[col] = pd.to_datetime(
                self.purchases[col], errors="coerce"
            )
        self.logins["session_date"] = pd.to_datetime(
            self.logins["session_date"], errors="coerce"
        )
        self.spend["event_date"] = pd.to_datetime(
            self.spend["event_date"], errors="coerce"
        )

    def _reclassify_genres(self) -> None:
        """Lump franchise titles (name contains 'KICKOFF') into Sports."""
        kickoff_mask = (
            self.purchases["title"]
            .str.upper()
            .str.contains("KICKOFF", na=False)
        )
        self.purchases.loc[kickoff_mask, "genre"] = "Sports"

    # ------------------------------------------------------------------
    # Feature builders (private)
    # ------------------------------------------------------------------

    @staticmethod
    def _genre_counts(purchases: pd.DataFrame) -> pd.DataFrame:
        """Count how many games per genre each player purchased."""
        counts = (
            purchases.groupby(["user_id", "genre"])
            .size()
            .unstack(fill_value=0)
        )
        return counts

    @staticmethod
    def _days_to_buy(purchases: pd.DataFrame) -> pd.DataFrame:
        """Average days between a game's launch and the player's purchase.

        Computed overall (``days_to_buy_new_games``) and for Sports
        titles only (``days_to_buy_sports``).
        """
        df = purchases.copy()
        df["dtb"] = (df["transaction_date"] - df["release_date"]).dt.days

        overall = df.groupby("user_id")["dtb"].mean().rename("days_to_buy_new_games")

        sports = df.loc[df["genre"] == "Sports"]
        sports_avg = (
            sports.groupby("user_id")["dtb"].mean().rename("days_to_buy_sports")
        )

        return pd.concat([overall, sports_avg], axis=1)

    @staticmethod
    def _login_features(
        logins: pd.DataFrame, release_date: pd.Timestamp
    ) -> pd.DataFrame:
        """Aggregate login features per player.

        Returns
        -------
        DataFrame with columns:
            total_logins, last_6months_logins, last_6months_sports_logins
        """
        total = logins.groupby("user_id")["session_count"].sum().rename("total_logins")

        six_months_ago = release_date - pd.DateOffset(months=6)
        recent = logins.loc[logins["session_date"] >= six_months_ago]

        recent_logins = (
            recent.groupby("user_id")["session_date"]
            .nunique()
            .rename("last_6months_logins")
        )

        kickoff_mask = (
            recent["title"].str.upper().str.contains("KICKOFF", na=False)
        )
        recent_sports = (
            recent.loc[kickoff_mask]
            .groupby("user_id")["session_date"]
            .nunique()
            .rename("last_6months_sports_logins")
        )

        return pd.concat([total, recent_logins, recent_sports], axis=1)

    @staticmethod
    def _spend_features(spend: pd.DataFrame) -> pd.DataFrame:
        """Count micro-transaction events on Sports vs. other games."""
        kickoff_mask = (
            spend["title"].str.upper().str.contains("KICKOFF", na=False)
        )

        sports_spend = (
            spend.loc[kickoff_mask]
            .groupby("user_id")
            .size()
            .rename("times_extra_spent_sports")
        )
        other_spend = (
            spend.loc[~kickoff_mask]
            .groupby("user_id")
            .size()
            .rename("times_extra_spent_other")
        )

        return pd.concat([sports_spend, other_spend], axis=1)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def build_features(
        self, release_date: str, target_game: str
    ) -> pd.DataFrame:
        """Build the full feature matrix for predicting purchases of *target_game*.

        Only data recorded **before** *release_date* is used so that
        no future information leaks into the features.

        Note: when splitting the resulting dataset, use ``stratify=y``
        to preserve class balance across train/test folds.

        Parameters
        ----------
        release_date : str
            ISO-formatted date string (e.g. ``"2021-03-18"``).
        target_game : str
            Title of the game whose purchase we want to predict.

        Returns
        -------
        pd.DataFrame
            One row per player with the following columns:

            * ``user_id`` -- player identifier
            * ``y`` -- target label (1 = bought *target_game*, 0 = did not)
            * ``Sports``, ``Shooter``, ``Action``, ``Racing`` -- genre purchase counts
            * ``days_to_buy_new_games`` -- mean days from launch to purchase (all genres)
            * ``days_to_buy_sports`` -- mean days from launch to purchase (Sports only)
            * ``total_logins`` -- total login count before release
            * ``last_6months_logins`` -- distinct login days in the 6 months before release
            * ``last_6months_sports_logins`` -- same, restricted to Sports games
            * ``times_extra_spent_sports`` -- micro-transaction events on Sports games
            * ``times_extra_spent_other`` -- micro-transaction events on non-Sports games
        """
        cutoff = pd.Timestamp(release_date)
        target_upper = target_game.strip().upper()

        # -- Target variable ------------------------------------------------
        target_purchases = self.purchases.loc[
            self.purchases["title"].str.upper() == target_upper, ["user_id"]
        ].drop_duplicates()
        target_purchases["y"] = 1

        base = self.sample[["user_id"]].copy()
        base = base.merge(target_purchases, on="user_id", how="left")
        base["y"] = base["y"].fillna(0).astype(int)

        # -- Filter to pre-release & exclude target game --------------------
        purchases = self.purchases.loc[
            (self.purchases["transaction_date"] < cutoff)
            & (self.purchases["title"].str.upper() != target_upper)
        ].copy()

        logins = self.logins.loc[
            (self.logins["session_date"] < cutoff)
            & (self.logins["title"].str.upper() != target_upper)
        ].copy()

        spend = self.spend.loc[
            (self.spend["event_date"] < cutoff)
            & (self.spend["title"].str.upper() != target_upper)
        ].copy()

        # -- Genre counts ---------------------------------------------------
        genre_counts = self._genre_counts(purchases)
        for col in self.GENRE_COLS:
            if col not in genre_counts.columns:
                genre_counts[col] = 0
        genre_counts = genre_counts[self.GENRE_COLS]

        # -- Days to buy ----------------------------------------------------
        dtb = self._days_to_buy(purchases)

        # -- Login features -------------------------------------------------
        login_feats = self._login_features(logins, cutoff)

        # -- Spend features -------------------------------------------------
        spend_feats = self._spend_features(spend)

        # -- Merge everything onto the base player list ---------------------
        features = (
            base.set_index("user_id")
            .join(genre_counts)
            .join(dtb)
            .join(login_feats)
            .join(spend_feats)
        )

        # -- Fill missing values --------------------------------------------
        count_cols = [
            "Sports",
            "Shooter",
            "Action",
            "Racing",
            "total_logins",
            "last_6months_logins",
            "last_6months_sports_logins",
            "times_extra_spent_sports",
            "times_extra_spent_other",
        ]
        days_cols = ["days_to_buy_new_games", "days_to_buy_sports"]

        for col in count_cols:
            if col not in features.columns:
                features[col] = 0
        features[count_cols] = features[count_cols].fillna(0)

        for col in days_cols:
            if col not in features.columns:
                features[col] = -1
        features[days_cols] = features[days_cols].fillna(-1)

        features = features.reset_index()

        # -- Guarantee column order -----------------------------------------
        ordered = [
            "user_id",
            "y",
            *self.GENRE_COLS,
            "days_to_buy_new_games",
            "days_to_buy_sports",
            "total_logins",
            "last_6months_logins",
            "last_6months_sports_logins",
            "times_extra_spent_sports",
            "times_extra_spent_other",
        ]
        return features[ordered]


# ----------------------------------------------------------------------
# Convenience function
# ----------------------------------------------------------------------


def load_and_build(
    data_dir: str = "data",
    release_date: str = "2021-03-18",
    target_game: str = "KICKOFF LEGENDS 5",
) -> tuple[pd.DataFrame, pd.Series]:
    """Build features and return *(X, y)* ready for model training.

    Parameters
    ----------
    data_dir : str
        Path to the directory containing the raw CSV files.
    release_date : str
        ISO-formatted release date of the target game.
    target_game : str
        Name of the game whose purchase is the prediction target.

    Returns
    -------
    X : pd.DataFrame
        Feature matrix (all columns except ``user_id`` and ``y``).
    y : pd.Series
        Binary target variable.
    """
    fe = FeatureEngineer(data_dir=data_dir)
    df = fe.build_features(release_date=release_date, target_game=target_game)

    y = df["y"]
    X = df.drop(columns=["user_id", "y"])
    return X, y


if __name__ == "__main__":
    X, y = load_and_build()
    print(f"Feature matrix shape: {X.shape}")
    print(f"Target distribution:\n{y.value_counts()}")
    print(f"\nSample features:\n{X.head()}")
