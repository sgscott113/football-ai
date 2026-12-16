"""
Predict PPR points for every active RB in an upcoming week.

    python predict.py                       # next week with games still to play
    python predict.py --season 2026 --week 15

The model is refitted on every game before the chosen week, so past weeks can be
replayed without using later results. Predictions assume the player plays.
"""

import argparse
from datetime import date

import pandas as pd

from baseline import BASELINES, PRODUCTION_MODEL, REFERENCE
from config import PREDICTIONS_DIR, TRAIN_SEASONS
from data_load import (
    POSITION, create_sequences, download_file, download_season_file, filter_and_clean, load_raw_data,
)

# Inactives are only named on game day, so they count as available beforehand
AVAILABLE_STATUSES = ["ACT", "INA"]


def next_week(schedule, today):
    """Season and week of the first regular-season game still to be played"""
    upcoming = schedule[schedule["home_score"].isna() & (schedule["gameday"] >= today)]
    if upcoming.empty:
        raise SystemExit("No upcoming regular-season games in the schedule.")
    first = upcoming.sort_values("gameday").iloc[0]
    return int(first["season"]), int(first["week"])


def matchups(schedule, season, week):
    """One row per team playing that week"""
    games = schedule[(schedule["season"] == season) & (schedule["week"] == week)]
    if games.empty:
        raise SystemExit(f"No regular-season games found for {season} week {week}.")
    home = games.rename(columns={"home_team": "team", "away_team": "opponent"}).assign(venue="home")
    away = games.rename(columns={"away_team": "team", "home_team": "opponent"}).assign(venue="away")
    return pd.concat([home, away])[["team", "opponent", "venue", "gameday"]]


def check_stats_are_current(games, schedule, season, week):
    """Stop if a finished earlier game has no stats yet; warn if one is unplayed"""
    earlier = schedule[(schedule["season"] == season) & (schedule["week"] < week)]
    played = earlier[earlier["home_score"].notna()]
    expected = set(zip(played["week"], played["home_team"])) | set(zip(played["week"], played["away_team"]))
    this_season = games[games["season"] == season]
    missing = expected - set(zip(this_season["week"], this_season["team"]))
    if missing:
        raise SystemExit(f"nflverse stats aren't complete yet, missing (week, team): {sorted(missing)}")
    if len(played) < len(earlier):
        print(f"  Warning: {len(earlier) - len(played)} games before week {week} haven't been played, "
              "so recent form will be out of date.")


def available_players(rosters, week):
    """Active RBs from the latest roster published for that week or earlier"""
    latest = rosters.loc[rosters["week"] <= week, "week"].max()
    if pd.isna(latest):
        raise SystemExit(f"No rosters published for week {week} or earlier.")
    if latest < week:
        print(f"  Warning: using week {latest} rosters, week {week} isn't published yet.")
    current = rosters[
        (rosters["week"] == latest)
        & (rosters["position"] == POSITION)
        & rosters["status"].isin(AVAILABLE_STATUSES)
    ].dropna(subset=["gsis_id"])
    players = current.rename(columns={"gsis_id": "player_id", "full_name": "player_name"})
    return players[["player_id", "player_name", "team"]].drop_duplicates("player_id")


def upcoming_sequences(past_games, players, week_matchups, season, week):
    """Training rows, and one row per upcoming player built by the same code"""
    upcoming = players.merge(week_matchups, on="team").assign(season=season, week=week)
    placeholders = upcoming.rename(columns={"team": "recent_team", "opponent": "opponent_team"})
    placeholders = placeholders[[c for c in past_games.columns if c in placeholders.columns]]

    rows = create_sequences(pd.concat([past_games, placeholders], ignore_index=True))
    is_upcoming = (rows["season"] == season) & (rows["target_week"] == week)
    features = rows[is_upcoming].merge(
        upcoming[["player_id", "venue", "gameday"]], on="player_id", validate="one_to_one"
    )
    return rows[~is_upcoming], features


def predict_week(raw, schedule, rosters, injuries, season, week):
    """Ranked predictions for one week, using only games played before it"""
    before = (raw["season"] < season) | ((raw["season"] == season) & (raw["week"] < week))
    raw = raw[before]
    check_stats_are_current(raw, schedule, season, week)
    past_games = filter_and_clean(raw)

    train_rows, features = upcoming_sequences(
        past_games, available_players(rosters, week), matchups(schedule, season, week), season, week
    )
    report = injuries[injuries["week"] == week].drop_duplicates("gsis_id", keep="last")
    last = past_games.sort_values(["season", "week"]).drop_duplicates("player_id", keep="last")
    last_played = last["season"].astype(str) + " wk " + last["week"].astype(str)

    result = features[["player_id", "player_name", "team", "opponent", "venue", "gameday"]].copy()
    result["predicted_points"] = BASELINES[PRODUCTION_MODEL](train_rows)(features).round(1)
    result["avg_last_8"] = BASELINES[REFERENCE](train_rows)(features).round(1)
    result["past_games_used"] = features["games_available"]
    result["last_played"] = result["player_id"].map(dict(zip(last["player_id"], last_played)))
    statuses = report.dropna(subset=["report_status"]).set_index("gsis_id")["report_status"].to_dict()
    result["injury_status"] = [statuses.get(player, "") for player in result["player_id"]]

    # Players ruled out stay in the file, but below everyone who might play
    result["_out"] = result["injury_status"] == "Out"
    result = result.sort_values(["_out", "predicted_points"], ascending=[True, False])
    result.insert(0, "rank", range(1, len(result) + 1))
    result["rank"] = result["rank"].where(~result["_out"]).astype("Int64")
    return result.drop(columns="_out").reset_index(drop=True)


def load_schedule():
    schedule = pd.read_csv(download_file("schedules", "games.csv", refresh=True), low_memory=False)
    return schedule[schedule["game_type"] == "REG"]


def main():
    parser = argparse.ArgumentParser(description="Predict RB PPR points for an upcoming week")
    parser.add_argument("--season", type=int)
    parser.add_argument("--week", type=int)
    parser.add_argument("--top", type=int, default=30, help="players to print (the CSV has all)")
    args = parser.parse_args()
    if (args.season is None) != (args.week is None):
        parser.error("--season and --week must be used together")

    schedule = load_schedule()
    season, week = args.season, args.week
    if season is None:
        season, week = next_week(schedule, date.today().isoformat())
    print(f"Predicting {season} week {week}")

    raw = load_raw_data(range(min(TRAIN_SEASONS), season + 1))
    rosters = pd.read_csv(
        download_season_file("weekly_rosters", "roster_weekly", season), low_memory=False
    )
    injuries = pd.read_csv(download_season_file("injuries", "injuries", season), low_memory=False)

    result = predict_week(raw, schedule, rosters, injuries, season, week)

    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    path = PREDICTIONS_DIR / f"rb_{season}_week_{week:02d}.csv"
    result.to_csv(path, index=False)

    print(f"\n{PRODUCTION_MODEL}, {len(result)} players. Assumes each player plays.\n")
    print(result.head(args.top).drop(columns="player_id").to_string(index=False))
    designated = injuries[(injuries["week"] == week) & injuries["report_status"].notna()]
    print(f"\nInjury designations so far: {designated['team'].nunique()} of "
          f"{len(matchups(schedule, season, week))} teams. A blank status doesn't mean healthy "
          "until a team's final report is out.")
    print(f"\nSaved to {path}")


if __name__ == "__main__":
    main()
