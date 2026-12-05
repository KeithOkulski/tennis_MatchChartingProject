#Tennis Database

"""
Split the Match Charting Project data into train / validation / test sets
by DATE (oldest -> newest), so the model is never tested on matches that
happened before the ones it trained on.

Usage (run from anywhere):
    python split_data.py                       # men's data, default folder
    python split_data.py --gender w            # women's data
    python split_data.py --data-dir "path/to/tennis_MatchChartingProject"

Output (written to ./splits_<gender>/):
    train.csv, val.csv, test.csv
Each row = one charted match, with a `player_1_won` label (1 or 0).
"""

import argparse
import glob
import os

import pandas as pd


def load_matches(data_dir, gender):
    path = os.path.join(data_dir, f"charting-{gender}-matches.csv")
    matches = pd.read_csv(path, low_memory=False)
    matches["Date"] = pd.to_datetime(matches["Date"].astype(str), format="%Y%m%d", errors="coerce")
    return matches.dropna(subset=["Date"])


def find_winners(data_dir, gender):
    """
    The matches file doesn't say who won, so we take the winner of the
    LAST point charted in each match (the last point of a completed match
    is won by the match winner). PtWinner is 1 or 2 = Player 1 / Player 2.
    """
    files = sorted(glob.glob(os.path.join(data_dir, f"charting-{gender}-points-*.csv")))
    if not files:
        raise FileNotFoundError(f"No charting-{gender}-points-*.csv files found in {data_dir}")

    parts = []
    for f in files:
        df = pd.read_csv(f, usecols=["match_id", "Pt", "PtWinner"], low_memory=False)
        last = df.loc[df.groupby("match_id")["Pt"].idxmax(), ["match_id", "PtWinner"]]
        parts.append(last)

    winners = pd.concat(parts).drop_duplicates("match_id", keep="last")
    winners["player_1_won"] = (winners["PtWinner"] == 1).astype(int)
    return winners[["match_id", "player_1_won"]]


def split_by_date(df, train_frac, val_frac):
    """Chronological split. Matches on the same date always stay together."""
    df = df.sort_values(["Date", "match_id"]).reset_index(drop=True)
    n = len(df)
    train_cut = df["Date"].iloc[int(n * train_frac)]
    val_cut = df["Date"].iloc[min(int(n * (train_frac + val_frac)), n - 1)]

    train = df[df["Date"] < train_cut]
    val = df[(df["Date"] >= train_cut) & (df["Date"] < val_cut)]
    test = df[df["Date"] >= val_cut]
    return train, val, test


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="tennis_MatchChartingProject",
                   help="Folder containing the charting-*.csv files")
    p.add_argument("--gender", choices=["m", "w"], default="m")
    p.add_argument("--train", type=float, default=0.70)
    p.add_argument("--val", type=float, default=0.15)
    args = p.parse_args()

    matches = load_matches(args.data_dir, args.gender)
    winners = find_winners(args.data_dir, args.gender)

    data = matches.merge(winners, on="match_id", how="inner")
    print(f"{len(matches)} matches in file, {len(data)} with a determined winner")

    train, val, test = split_by_date(data, args.train, args.val)

    out_dir = f"splits_{args.gender}"
    os.makedirs(out_dir, exist_ok=True)
    for name, part in [("train", train), ("val", val), ("test", test)]:
        part.to_csv(os.path.join(out_dir, f"{name}.csv"), index=False)
        print(f"{name:5s}: {len(part):5d} matches  "
              f"{part['Date'].min().date()} -> {part['Date'].max().date()}")

    print(f"\nSaved to ./{out_dir}/")


if __name__ == "__main__":
    main()