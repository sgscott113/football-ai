"""
Predict PPR points for every active RB, WR, TE and QB in an upcoming week.

    python predict.py                       # next week with games still to play
    python predict.py --season 2026 --week 15
    python predict.py --position WR         # just one position
    python predict.py --model ridge         # simpler model, trains instantly

The model is refitted on every game before the chosen week, so past weeks can be
replayed without using later results. Predictions assume the player plays.
"""

import argparse
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd

from baseline import BASELINES, REFERENCE
from config import FIRST_SEASON, POSITIONS, PREDICTIONS_DIR, TRAIN_SEASONS
from data_load import (
    build_rows, filter_and_clean, load_raw_data,
)
from features import AVAILABLE_STATUSES, RULED_OUT, add_snap_share, load_context_sources
from tracker import save_predictions
from train import fit_transformer

# The default should be whichever model wins in benchmark.py
MODELS = {"transformer": fit_transformer, "ridge": BASELINES["Ridge regression"]}
DEFAULT_MODEL = "transformer"
# Quarterbacks less likely than this to start are listed with ruled-out players. In
# 2020-2024 about 3% of them started.
BACKUP_CHANCE = 0.1
# A team's likeliest starter below this is flagged as unclear: in 2020-2024 at least 1 in
# 4 of them didn't start
CLEAR_STARTER_CHANCE = 0.8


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


def check_stats_are_current(games, snaps, schedule, season, week):
    """Stop if a finished earlier game has no stats yet; warn if one is unplayed"""
    earlier = schedule[(schedule["season"] == season) & (schedule["week"] < week)]
    played = earlier[earlier["home_score"].notna()]
    expected = set(zip(played["week"], played["home_team"])) | set(zip(played["week"], played["away_team"]))
    for name, df in [("stats", games), ("snap counts", snaps)]:
        this_season = df[df["season"] == season]
        missing = expected - set(zip(this_season["week"], this_season["team"]))
        if missing:
            raise SystemExit(
                f"nflverse {name} aren't complete yet, missing (week, team): {sorted(missing)}"
            )
    if len(played) < len(earlier):
        print(f"  Warning: {len(earlier) - len(played)} games before week {week} haven't been played, "
              "so recent form will be out of date.")


def rosters_as_of(rosters, season, week):
    """This season's rosters up to the week, reusing the latest one if it isn't out yet"""
    rosters = rosters[(rosters["season"] < season) | (rosters["week"] <= week)]
    current = rosters[rosters["season"] == season]
    latest = current["week"].max()
    if pd.isna(latest):
        raise SystemExit(f"No rosters published for {season} week {week} or earlier.")
    if latest < week:
        print(f"  Warning: using week {latest} rosters, week {week} isn't published yet.")
        rosters = pd.concat([rosters, current[current["week"] == latest].assign(week=week)])
    return rosters


def available_players(rosters, position, season, week):
    """Players at a position on an active roster that week"""
    current = rosters[
        (rosters["season"] == season)
        & (rosters["week"] == week)
        & (rosters["position"] == position)
        & rosters["status"].isin(AVAILABLE_STATUSES)
    ].dropna(subset=["gsis_id"])
    players = current.rename(columns={"gsis_id": "player_id", "full_name": "player_name"})
    return players[["player_id", "player_name", "team"]].drop_duplicates("player_id")


def upcoming_sequences(past_games, players, sources, position, season, week):
    """Training rows, and one row per upcoming player built by the same code"""
    upcoming = players.merge(matchups(sources["schedule"], season, week), on="team")
    upcoming = upcoming.assign(season=season, week=week)

    # Later weeks' rosters and reports mustn't be used when replaying an old week
    def up_to_week(df):
        return df[(df["season"] < season) | ((df["season"] == season) & (df["week"] <= week))]
    sources = {name: up_to_week(df) for name, df in sources.items()}

    rows = build_rows(past_games, sources, position, upcoming)
    is_upcoming = (rows["season"] == season) & (rows["target_week"] == week)
    features = rows[is_upcoming].drop(columns="player_name").merge(
        upcoming[["player_id", "player_name", "venue", "gameday"]], on="player_id", validate="one_to_one"
    )
    train_rows = rows[rows["target_points"].notna() & (rows["season"] >= TRAIN_SEASONS[0])]
    return train_rows, features


def predict_week(raw, sources, season, week, model=DEFAULT_MODEL, position="RB"):
    """Ranked predictions for one week, using only games played before it"""
    def before(df):
        return df[(df["season"] < season) | ((df["season"] == season) & (df["week"] < week))]

    raw, snaps = before(raw), before(sources["snaps"])
    check_stats_are_current(raw, snaps, sources["schedule"], season, week)
    past_games = add_snap_share(filter_and_clean(raw, position), snaps)
    sources = {**sources, "rosters": rosters_as_of(sources["rosters"], season, week)}

    train_rows, features = upcoming_sequences(
        past_games, available_players(sources["rosters"], position, season, week),
        sources, position, season, week,
    )
    injuries = sources["injuries"]
    injuries = injuries[injuries["season"] == season]
    report = injuries[injuries["week"] == week].drop_duplicates("gsis_id", keep="last")
    last = past_games.sort_values(["season", "week"]).drop_duplicates("player_id", keep="last")
    last_played = last["season"].astype(str) + " wk " + last["week"].astype(str)

    result = features[["player_id", "player_name", "team", "opponent", "venue", "gameday"]].copy()
    result["predicted_points"] = MODELS[model](train_rows)(features).round(1)
    result["expected_touches"] = features["expected_touches"].round(1)
    result["teammate_touches_out"] = features["teammate_touches_out"].round(1)
    result["teammate_touches_back"] = features["teammate_touches_back"].round(1)
    result["avg_last_8"] = BASELINES[REFERENCE](train_rows)(features).round(1)
    result["past_games_used"] = features["games_available"]
    result["last_played"] = result["player_id"].map(dict(zip(last["player_id"], last_played)))
    statuses = report.dropna(subset=["report_status"]).set_index("gsis_id")["report_status"].to_dict()
    result["injury_status"] = [statuses.get(player, "") for player in result["player_id"]]
    if position == "QB":
        result["start_chance"] = features["start_chance"].round(2)

    # Ruled-out players stay in the file, but below everyone who might play. That includes
    # Doubtful: none of the 204 RBs listed that way in 2013-2024 played. So do quarterbacks
    # who are very unlikely to start.
    result["_out"] = result["injury_status"].isin(RULED_OUT)
    if position == "QB":
        result["_out"] |= result["start_chance"] < BACKUP_CHANCE
    result = result.sort_values(["_out", "predicted_points"], ascending=[True, False])
    result.insert(0, "rank", range(1, len(result) + 1))
    result["rank"] = result["rank"].where(~result["_out"]).astype("Int64")
    return result.drop(columns="_out").reset_index(drop=True)


def unclear_starters(result):
    """Teams whose likeliest starting quarterback isn't clearly ahead, e.g. 'NE: T.DeVito 56%, D.Maye 44%'"""
    playing = result[~result["injury_status"].isin(RULED_OUT)].sort_values("start_chance", ascending=False)
    notes = []
    for team, group in playing.groupby("team", sort=True):
        if group["start_chance"].iloc[0] < CLEAR_STARTER_CHANCE:
            names = [f"{r.player_name} {r.start_chance:.0%}" for r in group.head(2).itertuples()]
            notes.append(f"{team}: {', '.join(names)}")
    return notes


def main():
    parser = argparse.ArgumentParser(description="Predict PPR points for an upcoming week")
    parser.add_argument("--season", type=int)
    parser.add_argument("--week", type=int)
    parser.add_argument("--position", choices=POSITIONS, help="default: every position")
    parser.add_argument("--model", choices=MODELS, default=DEFAULT_MODEL)
    parser.add_argument("--top", type=int, default=30, help="players to print per position (the CSV has all)")
    args = parser.parse_args()
    if (args.season is None) != (args.week is None):
        parser.error("--season and --week must be used together")

    today = datetime.now(ZoneInfo("America/New_York")).date()  # the schedule uses Eastern dates
    season, week = args.season, args.week
    # A season's last regular games are in January of the next year
    latest_season = season or (today.year if today.month >= 3 else today.year - 1)
    years = range(FIRST_SEASON, latest_season + 1)
    sources = load_context_sources(years)
    schedule = sources["schedule"]
    if season is None:
        season, week = next_week(schedule, today.isoformat())
    print(f"Predicting {season} week {week}")

    raw = load_raw_data(years)
    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    suffix = "" if args.model == DEFAULT_MODEL else f"_{args.model}"
    for position in [args.position] if args.position else POSITIONS:
        result = predict_week(raw, sources, season, week, model=args.model, position=position)
        path = PREDICTIONS_DIR / f"{position.lower()}_{season}_week_{week:02d}{suffix}.csv"
        result.to_csv(path, index=False)

        print(f"\n{position}. Model: {args.model}, {len(result)} players. Assumes each player plays.\n")
        print(result.head(args.top).drop(columns="player_id").to_string(index=False))
        if position == "QB" and (notes := unclear_starters(result)):
            print("\nStarter unclear (chance of starting). Check the news:")
            print("\n".join(f"  {note}" for note in notes))
        print(f"\nSaved to {path}")
        # Only the default model competes, so quick experiments don't enter the record
        if args.model == DEFAULT_MODEL:
            saved = save_predictions(result, schedule, position, season, week)
            print(f"Track record: {f'saved to {saved}' if saved else 'nothing saved, every game has started'}")

    injuries = sources["injuries"]
    this_week = (injuries["season"] == season) & (injuries["week"] == week)
    designated = injuries[this_week & injuries["report_status"].notna()]
    lines = schedule[(schedule["season"] == season) & (schedule["week"] == week)]
    if lines["total_line"].isna().any():
        print("\nWarning: some betting lines aren't posted yet, so league averages were used.")
    print(f"\nInjury designations so far: {designated['team'].nunique()} of "
          f"{len(matchups(schedule, season, week))} teams. A blank status doesn't mean healthy "
          "until a team's final report is out.")


if __name__ == "__main__":
    main()
