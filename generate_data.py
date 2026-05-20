"""
Synthetic data generation for the Gaming Analytics Prediction project.

Generates four CSV files simulating player behaviour around a fictional sports
game franchise. The prediction target is whether a player purchased
"KICKOFF LEGENDS 5".

Usage:
    python generate_data.py
"""

import hashlib
import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

SEED = 42
rng = np.random.default_rng(SEED)

N_PLAYERS = 5000
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

# ---------------------------------------------------------------------------
# Game catalogue
# ---------------------------------------------------------------------------
GAMES = [
    # (title, genre, release_date)
    ("KICKOFF LEGENDS",   "Sports",       "2017-03-15"),
    ("KICKOFF LEGENDS 2", "Sports",       "2018-03-22"),
    ("KICKOFF LEGENDS 3", "Sports",       "2019-03-14"),
    ("KICKOFF LEGENDS 4", "Sports",       "2020-03-20"),
    ("KICKOFF LEGENDS 5", "Sports",       "2021-03-18"),
    ("IRON FRONT",        "Shooter",      "2017-06-09"),
    ("IRON FRONT 2",      "Shooter",      "2019-04-11"),
    ("IRON FRONT 3",      "Shooter",      "2021-07-23"),
    ("SHADOW OPS",        "Action",       "2017-11-03"),
    ("SHADOW OPS 2",      "Action",       "2019-08-16"),
    ("VELOCITY",          "Racing",       "2018-05-25"),
    ("VELOCITY 2",        "Racing",       "2020-11-06"),
    ("EMPIRE DAWN",       "Strategy",     "2019-12-05"),
    ("ARENA CLASH",       "Battle Royale","2020-08-14"),
]

GAME_DF = pd.DataFrame(GAMES, columns=["title", "genre", "release_date"])
GAME_DF["release_date"] = pd.to_datetime(GAME_DF["release_date"])

SPORT_GAMES = GAME_DF[GAME_DF["genre"] == "Sports"]["title"].tolist()
NON_SPORT_GAMES = GAME_DF[GAME_DF["genre"] != "Sports"]["title"].tolist()

TARGET_GAME = "KICKOFF LEGENDS 5"
TARGET_LAUNCH = datetime(2021, 3, 18)
TARGET_END = datetime(2022, 2, 28)


def _make_id(index: int) -> str:
    """Deterministic SHA1-like 40-char hex hash for a player index."""
    return hashlib.sha1(f"player-{index}-seed{SEED}".encode()).hexdigest()


def _random_date_after_launch(launch: datetime, n: int, max_days: int = 365) -> np.ndarray:
    """
    Generate purchase dates concentrated in the first ~60 days after launch,
    tapering out over max_days.  Uses an exponential distribution.
    """
    delays = rng.exponential(scale=30, size=n).astype(int)
    delays = np.clip(delays, 0, max_days)
    dates = [launch + timedelta(days=int(d)) for d in delays]
    return np.array(dates, dtype="datetime64[D]")


# =========================================================================
# 1. users.csv
# =========================================================================
def generate_player_sample() -> pd.DataFrame:
    print("[1/4] Generating users.csv ...")

    ids = [_make_id(i) for i in range(N_PLAYERS)]

    # 40% buyers for slight class imbalance
    n_buyers = int(N_PLAYERS * 0.40)
    is_buyer = np.zeros(N_PLAYERS, dtype=bool)
    is_buyer[:n_buyers] = True
    rng.shuffle(is_buyer)

    purchase_dates = pd.Series([pd.NaT] * N_PLAYERS)
    buyer_idx = np.where(is_buyer)[0]

    # Buyers: purchase date between launch and end, exponential concentration
    delays = rng.exponential(scale=40, size=len(buyer_idx)).astype(int)
    max_delay = (TARGET_END - TARGET_LAUNCH).days
    delays = np.clip(delays, 0, max_delay)
    for j, idx in enumerate(buyer_idx):
        purchase_dates.iloc[idx] = TARGET_LAUNCH + timedelta(days=int(delays[j]))

    df = pd.DataFrame({"user_id": ids, "purchase_date": purchase_dates, "_buyer": is_buyer})
    return df


# =========================================================================
# 2. game_transactions.csv
# =========================================================================
def generate_player_purchases(player_df: pd.DataFrame) -> pd.DataFrame:
    print("[2/4] Generating game_transactions.csv ...")

    buyers = player_df[player_df["_buyer"]]["user_id"].values
    non_buyers = player_df[~player_df["_buyer"]]["user_id"].values

    records = []

    for pid in player_df["user_id"].values:
        is_buyer = pid in set(buyers)

        # --- Sports franchise games ---
        # Buyers own more sports titles on average
        if is_buyer:
            n_sport = rng.choice([3, 4, 5], p=[0.25, 0.45, 0.30])
        else:
            n_sport = rng.choice([0, 1, 2, 3], p=[0.20, 0.35, 0.30, 0.15])

        chosen_sport = rng.choice(SPORT_GAMES, size=min(n_sport, len(SPORT_GAMES)), replace=False)
        for game in chosen_sport:
            launch = GAME_DF.loc[GAME_DF["title"] == game, "release_date"].iloc[0]
            pdate = launch + timedelta(days=int(rng.exponential(30)))
            records.append(
                {
                    "title": game,
                    "user_id": pid,
                    "genre": "Sports",
                    "release_date": launch,
                    "transaction_date": pdate,
                }
            )

        # --- Non-sport games ---
        n_other = rng.choice([0, 1, 2], p=[0.40, 0.40, 0.20])
        chosen_other = rng.choice(NON_SPORT_GAMES, size=min(n_other, len(NON_SPORT_GAMES)), replace=False)
        for game in chosen_other:
            row = GAME_DF.loc[GAME_DF["title"] == game].iloc[0]
            launch = row["release_date"]
            pdate = launch + timedelta(days=int(rng.exponential(45)))
            records.append(
                {
                    "title": game,
                    "user_id": pid,
                    "genre": row["genre"],
                    "release_date": launch,
                    "transaction_date": pdate,
                }
            )

    df = pd.DataFrame(records)
    df["release_date"] = pd.to_datetime(df["release_date"]).dt.date
    df["transaction_date"] = pd.to_datetime(df["transaction_date"]).dt.date
    return df


# =========================================================================
# 3. sessions.csv
# =========================================================================
def generate_player_logins(player_df: pd.DataFrame, purchases_df: pd.DataFrame) -> pd.DataFrame:
    print("[3/4] Generating sessions.csv ...")

    buyers_set = set(player_df[player_df["_buyer"]]["user_id"].values)

    # Build a lookup: player -> list of (title, transaction_date)
    player_games = purchases_df.groupby("user_id").apply(
        lambda g: list(zip(g["title"], g["transaction_date"])), include_groups=False
    ).to_dict()

    records = []
    reference_date = TARGET_LAUNCH.date()  # KICKOFF LEGENDS 5 launch

    for pid in player_df["user_id"].values:
        is_buyer = pid in buyers_set
        owned = player_games.get(pid, [])
        if not owned:
            continue

        # Determine how many distinct login days this player has
        if is_buyer:
            n_login_days = int(rng.normal(30, 8))
        else:
            n_login_days = int(rng.normal(15, 7))
        n_login_days = max(1, n_login_days)

        # Spread login days over the 18 months before target game launch
        window_start = reference_date - timedelta(days=540)
        possible_days = [window_start + timedelta(days=d) for d in range(540)]
        chosen_days = rng.choice(possible_days, size=min(n_login_days, len(possible_days)), replace=False)

        for day in chosen_days:
            # Pick a game they own (weighted toward sports for buyers)
            game_names = [g for g, _ in owned]
            game = rng.choice(game_names)
            login_count = int(rng.integers(1, 11))
            records.append(
                {
                    "title": game,
                    "session_date": day,
                    "session_count": login_count,
                    "user_id": pid,
                }
            )

    df = pd.DataFrame(records)
    return df


# =========================================================================
# 4. mtx_events.csv
# =========================================================================
def generate_player_spend(player_df: pd.DataFrame, purchases_df: pd.DataFrame) -> pd.DataFrame:
    print("[4/4] Generating mtx_events.csv ...")

    buyers_set = set(player_df[player_df["_buyer"]]["user_id"].values)

    # Build lookup of owned sport games per player
    sport_purchases = purchases_df[purchases_df["genre"] == "Sports"]
    player_sport_games = sport_purchases.groupby("user_id")["title"].apply(list).to_dict()

    all_games_by_player = purchases_df.groupby("user_id")["title"].apply(list).to_dict()

    records = []

    for pid in player_df["user_id"].values:
        is_buyer = pid in buyers_set
        sport_games = player_sport_games.get(pid, [])
        all_games = all_games_by_player.get(pid, [])

        if not all_games:
            continue

        # Buyers spend on sports games ~3x more often
        if is_buyer and sport_games:
            n_spend = rng.poisson(3)  # average ~3 spend events
            for _ in range(n_spend):
                game = rng.choice(sport_games)
                launch = GAME_DF.loc[GAME_DF["title"] == game, "release_date"].iloc[0]
                day = launch + timedelta(days=int(rng.exponential(90)))
                records.append({"title": game, "event_date": day.date(), "user_id": pid})
        else:
            # Non-buyers: occasional spend
            if rng.random() < 0.25:
                game = rng.choice(all_games)
                launch = GAME_DF.loc[GAME_DF["title"] == game, "release_date"].iloc[0]
                day = launch + timedelta(days=int(rng.exponential(120)))
                records.append({"title": game, "event_date": day.date(), "user_id": pid})

    df = pd.DataFrame(records)
    return df


# =========================================================================
# Main
# =========================================================================
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    player_df = generate_player_sample()
    purchases_df = generate_player_purchases(player_df)
    logins_df = generate_player_logins(player_df, purchases_df)
    spend_df = generate_player_spend(player_df, purchases_df)

    # Write CSVs (drop internal helper column)
    sample_out = player_df.drop(columns=["_buyer"])
    sample_out.to_csv(os.path.join(OUTPUT_DIR, "users.csv"), index=False)
    purchases_df.to_csv(os.path.join(OUTPUT_DIR, "game_transactions.csv"), index=False)
    logins_df.to_csv(os.path.join(OUTPUT_DIR, "sessions.csv"), index=False)
    spend_df.to_csv(os.path.join(OUTPUT_DIR, "mtx_events.csv"), index=False)

    print("\nDone. Output files:")
    for fname in ["users.csv", "game_transactions.csv", "sessions.csv", "mtx_events.csv"]:
        fpath = os.path.join(OUTPUT_DIR, fname)
        size_kb = os.path.getsize(fpath) / 1024
        n_rows = len(pd.read_csv(fpath))
        print(f"  {fname:30s} {n_rows:>7,} rows  {size_kb:>8.1f} KB")


if __name__ == "__main__":
    main()
