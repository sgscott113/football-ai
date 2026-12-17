"""
Keep score against the experts, using predictions saved before kickoff.

    python tracker.py                        # score every finished week
    python tracker.py --week 15              # one week, with the biggest disagreements

predict.py saves our predictions here each time it runs, only for games that haven't
started. Expert rankings are looked up from a dated archive when scoring. They are
never shown to the model, so this stays a fair contest.
"""

import argparse
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import pandas as pd

from config import POSITIONS, TRACK_RECORD_DIR
from data_load import filter_and_clean, load_raw_data
from download import download_file
from features import TEAM_RENAMES

SAVED_COLUMNS = [
    "position", "season", "week", "player_id", "player_name", "team", "opponent", "predicted_points",
    "injury_status", "kickoff", "saved_at",
]
# A disagreement worth noting, in places on the week's list
BIG_GAP = 10


def kickoffs(schedule):
    """Kickoff time (UTC) for each team's regular-season games"""
    games = schedule[schedule["game_type"] == "REG"]
    # nflverse lists times in Eastern; a game without one yet counts as starting at midnight
    eastern = pd.to_datetime(games["gameday"] + " " + games["gametime"].fillna("00:00"))
    games = games.assign(kickoff=eastern.dt.tz_localize(ZoneInfo("America/New_York")).dt.tz_convert("UTC"))
    sides = [games.rename(columns={side: "team"}) for side in ("home_team", "away_team")]
    teams = pd.concat(sides)[["season", "week", "team", "kickoff"]]
    return teams.assign(team=teams["team"].replace(TEAM_RENAMES))


def save_predictions(result, schedule, position, season, week, now=None, folder=TRACK_RECORD_DIR):
    """Save predictions for games that haven't started. Returns the path, or None if none are left"""
    now = now or datetime.now(timezone.utc)
    rows = result.assign(position=position, season=season, week=week, saved_at=now)
    rows = rows.merge(kickoffs(schedule), on=["season", "week", "team"], how="left", validate="many_to_one")
    rows = rows[rows["kickoff"] > now]
    if rows.empty:
        return None
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{season}_week_{week:02d}_{position}_{now:%Y%m%dT%H%M%SZ}.csv"
    rows[SAVED_COLUMNS].to_csv(path, index=False)
    return path


def load_saved(folder=TRACK_RECORD_DIR):
    """The last prediction saved before kickoff for each player and week"""
    files = sorted(folder.glob("*_week_*.csv"))
    if not files:
        return pd.DataFrame(columns=SAVED_COLUMNS)
    saved = pd.concat([pd.read_csv(f, parse_dates=["kickoff", "saved_at"]) for f in files])
    # The first saves were running backs only and didn't record a position
    saved["position"] = saved["position"].fillna("RB") if "position" in saved else "RB"
    saved = saved[saved["saved_at"] < saved["kickoff"]]
    return saved.sort_values("saved_at").drop_duplicates(["position", "season", "week", "player_id"], keep="last")


def week_is_final(schedule, games, season, week):
    """True once every game has a score and nflverse has published its stats"""
    slate = schedule[
        (schedule["game_type"] == "REG") & (schedule["season"] == season) & (schedule["week"] == week)
    ]
    if slate.empty or slate["home_score"].isna().any():
        return False
    teams = set(slate["home_team"]) | set(slate["away_team"])
    posted = games[(games["season"] == season) & (games["week"] == week)]["team"]
    return {TEAM_RENAMES.get(t, t) for t in teams} <= set(posted)


def score_week(week, position):
    """Compare both lists on players the experts ranked who then played"""
    from expert_benchmark import week_scores

    pool, top = POSITIONS[position]["pool"], POSITIONS[position]["top"]
    week = week.copy()
    week["our_rank"] = week["predicted_points"].rank(method="first", ascending=False)
    week["their_rank"] = week["expert_rank"].rank(method="first")
    week["actual_rank"] = week["target_points"].rank(method="first", ascending=False)
    week["candidate"] = (week["our_rank"] <= pool) | (week["their_rank"] <= pool)
    scores = {
        "ours": week_scores(week, week["predicted_points"].to_numpy(), top),
        "experts": week_scores(week, -week["expert_rank"].to_numpy(), top),
    }

    apart = week[week["candidate"] & ((week["our_rank"] - week["their_rank"]).abs() >= BIG_GAP)].copy()
    our_miss = (apart["our_rank"] - apart["actual_rank"]).abs()
    their_miss = (apart["their_rank"] - apart["actual_rank"]).abs()
    apart["closer"] = "tie"
    apart.loc[our_miss < their_miss, "closer"] = "us"
    apart.loc[our_miss > their_miss, "closer"] = "experts"
    return scores, apart


def build_record(saved, schedule, raw, rankings, position):
    """Score one position's saves for every week that's finished. Returns the weekly scores and disagreements"""
    from expert_benchmark import attach_rankings, team_dates

    actual = filter_and_clean(raw, position)[["player_id", "season", "week", "fantasy_points_ppr"]]
    actual = actual.rename(columns={"fantasy_points_ppr": "target_points"})
    dates = team_dates(schedule)

    records, disagreements = [], []
    for (season, week), rows in saved.groupby(["season", "week"]):
        if not week_is_final(schedule, raw, season, week):
            continue
        played = rows.merge(actual, on=["player_id", "season", "week"])
        error = (played["predicted_points"] - played["target_points"]).abs()
        record = {"season": season, "week": week, "players": len(played), "our_avg_miss": error.mean()}

        matched = attach_rankings(played.rename(columns={"week": "target_week"}), rankings, dates)
        matched = matched.dropna(subset=["expert_rank"]) if len(matched) else matched
        if len(matched) == 0:
            print(f"{season} week {week}: no expert ranking was captured in time.")
        else:
            scores, apart = score_week(matched, position)
            record["compared"] = len(matched)
            for side, values in scores.items():
                record.update({f"{side}_{name}": value for name, value in values.items()})
            disagreements.append(apart.assign(season=season, week=week))
        records.append(record)
    return pd.DataFrame(records), pd.concat(disagreements) if disagreements else pd.DataFrame()


def print_record(records, disagreements, position, show_players):
    compared = records.dropna(subset=["compared"]) if "compared" in records else records.iloc[:0]
    print(f"\n{position}. Our average miss: {records['our_avg_miss'].mean():.2f} points over {len(records)} week(s)")
    if compared.empty:
        return

    top = POSITIONS[position]["top"]
    labels = {
        "start_sit_right": "Start/sit calls right", "elite_points": f"Top {top[0]} average points",
        "starter_points": f"Top {top[1]} average points", "rank_corr": "Rank correlation",
    }
    table = pd.DataFrame({
        label: {
            "Us": compared[f"ours_{name}"].mean(),
            "Experts": compared[f"experts_{name}"].mean(),
            "Weeks we won": f"{(compared[f'ours_{name}'] > compared[f'experts_{name}']).sum()} of {len(compared)}",
        }
        for name, label in labels.items()
    }).T
    print(f"\nUs against the experts, {int(compared['compared'].sum())} player-games\n")
    print(table.to_string(float_format=lambda v: f"{v:.3f}"))
    if len(compared) > 1:
        columns = ["season", "week", "compared", "ours_start_sit_right", "experts_start_sit_right"]
        print("\nStart/sit calls right, by week\n")
        print(compared[columns].round(3).to_string(index=False))

    if len(disagreements):
        closer = disagreements["closer"].value_counts()
        print(f"\nWhen we were {BIG_GAP}+ places apart: we were closer {closer.get('us', 0)} times, "
              f"the experts {closer.get('experts', 0)}, tied {closer.get('tie', 0)}.")
        if show_players:
            columns = ["player_name", "team", "our_rank", "their_rank", "actual_rank", "target_points", "closer"]
            gap = (disagreements["our_rank"] - disagreements["their_rank"]).abs()
            shown = disagreements.loc[gap.sort_values(ascending=False).index, columns].head(15)
            shown = shown.astype({c: int for c in columns if c.endswith("_rank")})
            print("\n" + shown.to_string(index=False))
    if len(compared) < 30:
        print("\nOne week, or even one season, is mostly luck. A gap of 1 call in 100 takes several "
              "seasons to show up reliably.")


def main():
    parser = argparse.ArgumentParser(description="Score saved predictions against the experts")
    parser.add_argument("--week", type=int, help="only this week, listing the biggest disagreements")
    parser.add_argument("--position", choices=POSITIONS, help="default: every position")
    parser.add_argument("--season", type=int, help="only this season (default: the latest saved)")
    args = parser.parse_args()

    saved = load_saved()
    if saved.empty:
        raise SystemExit("No saved predictions yet. Run: python predict.py")
    saved = saved[saved["season"] == (args.season or saved["season"].max())]
    if args.week is not None:
        saved = saved[saved["week"] == args.week]
    if saved.empty:
        raise SystemExit("No predictions were saved before kickoff for that week.")

    from expert_benchmark import load_rankings

    schedule = pd.read_csv(download_file("schedules", "games.csv", refresh=True), low_memory=False)
    raw = load_raw_data(sorted(saved["season"].unique()))
    finished = [
        key for key in saved.groupby(["season", "week"]).groups if week_is_final(schedule, raw, *key)
    ]
    for season, week in saved.groupby(["season", "week"]).groups:
        if (season, week) not in finished:
            print(f"{season} week {week}: not finished, or stats aren't published yet.")
    if not finished:
        raise SystemExit("Nothing to score yet.")

    # One download of the expert archive covers every position
    refresh = True
    for position in [args.position] if args.position else POSITIONS:
        ours = saved[saved["position"] == position]
        if ours.empty:
            continue
        rankings = load_rankings(position, refresh=refresh)
        refresh = False
        records, disagreements = build_record(ours, schedule, raw, rankings, position)
        if not records.empty:
            print_record(records, disagreements, position, show_players=args.week is not None)


if __name__ == "__main__":
    main()
