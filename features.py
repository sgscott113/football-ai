"""
Pregame context for each player-game: matchup, betting lines and availability.

Everything here is known before kickoff. Injury reports and betting lines in past
seasons are the final ones, so predictions made early in a week see less than this.
"""

import numpy as np
import pandas as pd

from config import PROFILE_FEATURES
from download import download_file, download_season_file

# Older files use the franchise's code at the time; stats files use the current one
TEAM_RENAMES = {"OAK": "LV", "SD": "LAC", "STL": "LA"}

RULED_OUT = ["Out", "Doubtful"]
# Inactives are only named on game day, so they count as available beforehand
AVAILABLE_STATUSES = ["ACT", "INA"]
RESERVE_STATUSES = ["RES", "RSN", "RSR", "PUP", "NWT", "SUS", "EXE"]

# An absence only shifts work if it's recent; after that teammates' own history shows it
RECENT_WEEKS = 4
DEFENSE_GAMES = 8
TEAM_GAMES = 8


def touches_of(games):
    """Each game's touches: carries and targets, or for quarterbacks dropbacks and carries"""
    return games["touches"] if "touches" in games else games["carries"] + games["targets"]


def load_context_sources(years):
    """Schedule, injuries, rosters and snap counts for the given seasons"""
    def seasons(release, prefix):
        return pd.concat(
            [pd.read_csv(download_season_file(release, prefix, y), low_memory=False) for y in years],
            ignore_index=True,
        )

    schedule = pd.read_csv(download_file("schedules", "games.csv", refresh=True), low_memory=False)
    schedule = schedule[(schedule["game_type"] == "REG") & schedule["season"].isin(years)].copy()
    injuries = seasons("injuries", "injuries")
    rosters = seasons("weekly_rosters", "roster_weekly")
    snaps = seasons("snap_counts", "snap_counts")

    for df, columns in [(schedule, ["home_team", "away_team"]), (injuries, ["team"]), (rosters, ["team"]), (snaps, ["team"])]:
        df[columns] = df[columns].replace(TEAM_RENAMES)

    # Snap counts use Pro Football Reference ids
    players = pd.read_csv(download_file("players", "players.csv", refresh=True), low_memory=False)
    ids = players.dropna(subset=["pfr_id", "gsis_id"]).drop_duplicates("pfr_id")
    snaps["player_id"] = snaps["pfr_player_id"].map(ids.set_index("pfr_id")["gsis_id"])

    return {
        "schedule": schedule,
        "injuries": injuries[injuries["game_type"] == "REG"],
        "rosters": rosters[rosters["game_type"] == "REG"],
        "snaps": snaps[snaps["game_type"] == "REG"],
    }


def add_snap_share(games, snaps):
    """Share of the offense's snaps each player was on the field for (0 to 1)"""
    snaps = snaps.dropna(subset=["player_id"])[["player_id", "season", "week", "offense_pct"]]
    snaps = snaps.drop_duplicates(["player_id", "season", "week"])
    games = games.merge(snaps, on=["player_id", "season", "week"], how="left", validate="one_to_one")
    games["offense_pct"] = games["offense_pct"].fillna(0)
    return games


def team_games(schedule):
    """One row per team per game, with the betting lines from that team's side"""
    keep = ["season", "week", "team", "opponent", "is_home", "implied_total", "spread"]
    # nflverse's spread_line is positive when the home team is favored
    home = schedule.rename(columns={"home_team": "team", "away_team": "opponent"}).assign(
        is_home=1.0, spread=schedule["spread_line"]
    )
    away = schedule.rename(columns={"away_team": "team", "home_team": "opponent"}).assign(
        is_home=0.0, spread=-schedule["spread_line"]
    )
    both = pd.concat([home, away], ignore_index=True)
    both["implied_total"] = (both["total_line"] + both["spread"]) / 2
    return both[keep]


def points_allowed(games, schedule_teams):
    """PPR points each defense gave up to this position per game over its previous DEFENSE_GAMES games"""
    allowed = games.groupby(["season", "week", "opponent_team"])["fantasy_points_ppr"].sum()
    defense = schedule_teams[["season", "week", "team"]].merge(
        allowed.rename("allowed").rename_axis(["season", "week", "team"]).reset_index(),
        on=["season", "week", "team"], how="left",
    ).sort_values(["team", "season", "week"])
    defense["opp_points_allowed"] = defense.groupby("team")["allowed"].transform(
        lambda s: s.shift(1).rolling(DEFENSE_GAMES, min_periods=1).mean()
    )
    return defense.rename(columns={"team": "opponent"})[
        ["season", "week", "opponent", "opp_points_allowed"]
    ]


def absent_touches(games, injuries, rosters):
    """Average touches of each player who is ruled out or on reserve, if he played recently"""
    hurt = injuries[injuries["report_status"].isin(RULED_OUT)]
    reserve = rosters[rosters["status"].isin(RESERVE_STATUSES)]
    absent = pd.concat([hurt, reserve])[["gsis_id", "season", "week"]]
    absent = absent.dropna().drop_duplicates().rename(columns={"gsis_id": "player_id"})

    form = games.sort_values(["player_id", "season", "week"])
    form = form.assign(touches=touches_of(form))
    form["touches"] = form.groupby("player_id")["touches"].transform(
        lambda s: s.rolling(8, min_periods=1).mean()
    )
    form = form.rename(columns={"week": "last_week", "recent_team": "team"})
    merged = absent.merge(
        form[["player_id", "season", "last_week", "team", "touches"]], on=["player_id", "season"]
    )
    gap = merged["week"] - merged["last_week"]
    merged = merged[(gap >= 1) & (gap <= RECENT_WEEKS)]
    merged = merged.sort_values("last_week").drop_duplicates(["player_id", "season", "week"], keep="last")
    return merged[["player_id", "season", "week", "team", "touches"]]


def listed_players(injuries, rosters):
    """Active players listed at the position being predicted who weren't ruled out beforehand"""
    hurt = injuries[injuries["report_status"].isin(RULED_OUT)][["gsis_id", "season", "week"]]
    available = rosters[rosters["at_position"] & rosters["status"].isin(AVAILABLE_STATUSES)]
    available = available[["gsis_id", "season", "week", "team"]].dropna()
    available = available.drop_duplicates(["gsis_id", "season", "week"])
    available = available.merge(hurt.drop_duplicates(), how="left", indicator=True)
    available = available[available["_merge"] == "left_only"].drop(columns="_merge")
    return available.rename(columns={"gsis_id": "player_id"})


def added_touches(games, injuries, rosters, schedule_teams):
    """
    Average touches of each available player, scaled by the share of his team's recent games he missed.

    A player's own history looks too good when it was built while a teammate was hurt or
    playing elsewhere. This is the work now back in competition.
    """
    available = listed_players(injuries, rosters)

    # Number each team's games by how many it had already played, so games still to come
    # never count as missed
    played = games[["player_id", "season", "week", "recent_team"]].rename(columns={"recent_team": "team"})
    team_weeks = schedule_teams[["season", "week", "team"]].sort_values(["team", "season", "week"])
    team_weeks = team_weeks.merge(
        played[["season", "week", "team"]].drop_duplicates().assign(done=1), how="left"
    )
    done = team_weeks["done"].fillna(0)
    team_weeks["game"] = (done.groupby(team_weeks["team"]).cumsum() - done).astype(int)
    available = available.merge(team_weeks.drop(columns="done"), on=["season", "week", "team"])
    played = played.merge(team_weeks[done.to_numpy() == 1].drop(columns="done"), on=["season", "week", "team"])

    # Share of the team's last TEAM_GAMES games each available player missed
    available = available.reset_index(drop=True)
    recent = available.loc[available.index.repeat(TEAM_GAMES), ["player_id", "team", "game"]]
    recent["row"] = recent.index
    recent["game"] -= np.tile(np.arange(1, TEAM_GAMES + 1), len(available))
    recent = recent[recent["game"] >= 0].merge(
        played[["player_id", "team", "game"]].assign(there=1), on=["player_id", "team", "game"], how="left"
    )
    available["missed"] = 1 - recent["there"].fillna(0).groupby(recent["row"]).mean()

    # His average touches, if he has played since the start of last season
    form = games.assign(
        when=games["season"] * 100 + games["week"], touches=touches_of(games)
    ).sort_values("when")
    form["touches"] = form.groupby("player_id")["touches"].transform(
        lambda s: s.rolling(8, min_periods=1).mean()
    )
    form = form[["player_id", "when", "touches", "season"]].rename(columns={"season": "last_season"})
    available["when"] = available["season"] * 100 + available["week"]
    available = pd.merge_asof(
        available.sort_values("when"), form, on="when", by="player_id", allow_exact_matches=False
    )
    available = available[available["season"] - available["last_season"] <= 1]
    available["touches"] *= available["missed"].fillna(0)
    return available[["player_id", "season", "week", "team", "touches"]]


def teammates_total(rows, players):
    """For each row, the touches in players summed over his team, leaving himself out"""
    keys = ["season", "week", "team"]
    total = players.groupby(keys)["touches"].sum().rename("total").reset_index()
    own = players.rename(columns={"touches": "own"})
    merged = rows[["player_id", *keys]].merge(total, on=keys, how="left")
    merged = merged.merge(own, on=["player_id", *keys], how="left", validate="many_to_one")
    return (merged["total"].fillna(0) - merged["own"].fillna(0)).to_numpy()


def add_profile(rows, games, sources):
    """
    Add every PROFILE_FEATURES column: longer-run production, draft position, experience.

    Eight games say little about players whose scoring swings a lot, like receivers.
    """
    history = games.sort_values(["player_id", "season", "week"])
    history = history.assign(
        when=history["season"] * 100 + history["week"],
        points=history["fantasy_points_ppr"], touches=touches_of(history),
    )
    by_player = history.groupby("player_id")
    for stat in ["points", "touches"]:
        for n in [16, 32]:
            history[f"{stat}_last_{n}"] = by_player[stat].transform(
                lambda s: s.rolling(n, min_periods=1).mean()
            )
        history[f"{stat}_long_run"] = by_player[stat].transform(lambda s: s.ewm(halflife=20).mean())
    # Best 8-game average over the last couple of seasons
    history["best_stretch"] = by_player["points"].transform(
        lambda s: s.rolling(8, min_periods=4).mean().rolling(32, min_periods=1).max()
    ).fillna(history["points_last_16"])

    made = [c for c in PROFILE_FEATURES if c in history.columns]
    rows = rows.assign(when=rows["season"] * 100 + rows["week"], order=np.arange(len(rows)))
    rows = pd.merge_asof(
        rows.sort_values("when"), history[["player_id", "when", *made]].sort_values("when"),
        on="when", by="player_id", allow_exact_matches=False,
    ).sort_values("order").reset_index(drop=True).drop(columns=["when", "order"])

    people = sources["rosters"].dropna(subset=["gsis_id"])
    pick = people.groupby("gsis_id")["draft_number"].max()
    # Log scale, because pick 1 and 30 differ more than 201 and 230. Undrafted counts as 260
    rows["draft_pick"] = np.log(rows["player_id"].map(pick).fillna(260).astype(float))
    years = people.groupby(["gsis_id", "season"])["years_exp"].max().rename("years_played")
    years = years.rename_axis(["player_id", "season"]).reset_index()
    rows = rows.merge(years, on=["player_id", "season"], how="left")
    rows["years_played"] = rows["years_played"].fillna(0).clip(0, 12).astype(float)
    rows["years_played_squared"] = rows["years_played"] ** 2
    rows["draft_pick_if_young"] = rows["draft_pick"] * (rows["years_played"] <= 2)
    return rows


def add_context(rows, games, sources):
    """Add every GAME_FEATURES column to rows made by create_sequences"""
    rows = rows.rename(columns={"target_week": "week"})
    size = len(rows)
    teams = team_games(sources["schedule"])
    rows = add_profile(rows, games, sources)

    # Matchup and betting lines
    rows = rows.merge(teams.drop(columns="opponent"), on=["season", "week", "team"], how="left")
    rows = rows.merge(points_allowed(games, teams), on=["season", "week", "opponent"], how="left")
    # Lines aren't posted far ahead, and a defense has no history in the first week of data
    rows = rows.fillna({
        "implied_total": teams["implied_total"].mean(),
        "spread": 0.0,
        "opp_points_allowed": rows["opp_points_allowed"].mean(),
    })

    # Work left behind by absent teammates, and work coming back
    rows["teammate_touches_out"] = teammates_total(
        rows, absent_touches(games, sources["injuries"], sources["rosters"])
    )
    rows["teammate_touches_back"] = teammates_total(
        rows, added_touches(games, sources["injuries"], sources["rosters"], teams)
    )

    # How current the player's history is
    last = games[["player_id", "season", "week", "recent_team"]].sort_values(["season", "week"])
    last = last.assign(
        when=last["season"] * 100 + last["week"],
        last_season=last["season"], last_week=last["week"],
        games_that_season=last.groupby(["player_id", "season"]).cumcount() + 1,
    ).drop(columns=["season", "week"])
    rows["when"], rows["order"] = rows["season"] * 100 + rows["week"], np.arange(len(rows))
    rows = pd.merge_asof(
        rows.sort_values("when"), last, on="when", by="player_id", allow_exact_matches=False
    ).sort_values("order").reset_index(drop=True)
    same_season = rows["last_season"] == rows["season"]
    rows["weeks_missed"] = (rows["week"] - rows["last_week"] - 1).where(same_season, 0).clip(0, 8)
    rows["changed_team"] = (rows["recent_team"] != rows["team"]).astype(float)
    rows["games_this_season"] = rows["games_that_season"].where(same_season, 0).clip(upper=8)
    rows = rows.drop(columns=["when", "order", "recent_team", "last_season", "last_week", "games_that_season"])

    # Not a model input by itself, but it changes the chance of playing
    questionable = sources["injuries"].query("report_status == 'Questionable'")
    questionable = questionable[["gsis_id", "season", "week"]].drop_duplicates().assign(questionable=1.0)
    rows = rows.merge(questionable.rename(columns={"gsis_id": "player_id"}), on=["player_id", "season", "week"], how="left")
    rows["questionable"] = rows["questionable"].fillna(0.0)

    if len(rows) != size:
        raise ValueError("Adding context changed the number of rows")
    return rows.rename(
        columns={"week": "target_week"}
    )
