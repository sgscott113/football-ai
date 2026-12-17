"""
Compare our predictions with FantasyPros' weekly expert consensus RB rankings.

    python expert_benchmark.py

Both sides are judged on the same player-games: RBs the experts ranked who then
played. Every prediction for a season comes from earlier seasons only. The held-out
test season isn't used.
"""

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LinearRegression

from baseline import BASELINES, REFERENCE
from config import TRAIN_SEASONS, VAL_SEASON, target_column
from benchmark import load_split
from download import download_file, download_url
from features import TEAM_RENAMES
from train import fit_transformer

ARCHIVE_URL = "https://github.com/dynastyprocess/data/raw/master/files"
WEEKLY_PPR_RB_PAGES = ["/nfl/rankings/ppr-rb.php", "ppr-rb"]

FIRST_RANKED_SEASON = 2020
# The first ranked season is only used to learn how ranks translate into points
SCORED_SEASONS = range(FIRST_RANKED_SEASON + 1, VAL_SEASON + 1)


def load_rankings(refresh=False):
    """Every archived weekly PPR RB ranking, with nflverse player ids"""
    ranks = pd.read_parquet(download_url(f"{ARCHIVE_URL}/db_fpecr.parquet", "db_fpecr.parquet", refresh))
    ranks = ranks[ranks["fp_page"].isin(WEEKLY_PPR_RB_PAGES)]
    ranks = ranks.assign(scrape_date=pd.to_datetime(ranks["scrape_date"]), fp_id=ranks["id"].astype(str))

    ids = pd.read_csv(download_url(f"{ARCHIVE_URL}/db_playerids.csv", "db_playerids.csv", refresh), low_memory=False)
    ids = ids.dropna(subset=["fantasypros_id", "gsis_id"])
    ids = ids.assign(fp_id=ids["fantasypros_id"].astype(int).astype(str)).drop_duplicates("fp_id")
    ranks = ranks.merge(ids[["fp_id", "gsis_id"]], on="fp_id", how="left")
    return ranks.rename(columns={"gsis_id": "player_id", "ecr": "expert_rank"})[
        ["player_id", "player", "scrape_date", "expert_rank"]
    ]


def team_dates(schedule):
    """When each team plays, one row per team per game"""
    games = schedule[schedule["game_type"] == "REG"].assign(gameday=lambda d: pd.to_datetime(d["gameday"]))
    sides = [games.rename(columns={side: "team"}) for side in ("home_team", "away_team")]
    dates = pd.concat(sides)[["season", "week", "team", "gameday"]]
    return dates.assign(team=dates["team"].replace(TEAM_RENAMES)).rename(columns={"week": "target_week"})


def attach_rankings(rows, rankings, dates):
    """
    Add the last ranking captured before most of each week's games.

    Games on or before the capture date are dropped, because experts may have already
    seen them start.
    """
    rows = rows.merge(dates, on=["season", "target_week", "team"], how="left", validate="many_to_one")
    captures = np.sort(rankings["scrape_date"].unique())
    matched = []
    for _, week in rows.groupby(["season", "target_week"]):
        main_day = week["gameday"].mode().iloc[0]
        earlier = captures[(captures < main_day) & (captures >= main_day - pd.Timedelta(days=6))]
        if len(earlier) == 0:
            continue
        capture = earlier[-1]
        ranking = rankings[rankings["scrape_date"] == capture].dropna(subset=["player_id"])
        ranking = ranking.drop_duplicates("player_id")[["player_id", "expert_rank"]]
        matched.append(week[week["gameday"] > capture].merge(ranking, on="player_id", how="left"))
    return pd.concat(matched, ignore_index=True) if matched else rows.iloc[:0]


def add_predictions(history, seasons):
    """Our models' predictions for each season, trained on the seasons before it"""
    out = []
    for season in seasons:
        print(f"Predicting {season} from earlier seasons...")
        train_df, df = history[history["season"] < season], history[history["season"] == season].copy()
        df["Transformer"] = fit_transformer(train_df)(df)
        df["Ridge"] = BASELINES["Ridge regression"](train_df)(df)
        df[REFERENCE] = BASELINES[REFERENCE](train_df)(df)
        out.append(df)
    return pd.concat(out, ignore_index=True)


def add_experts_and_blend(ranked):
    """Expert ranks as points, and a blend with the Transformer, learned on earlier seasons"""
    out = []
    for season in SCORED_SEASONS:
        past, now = ranked[ranked["season"] < season].copy(), ranked[ranked["season"] == season].copy()
        to_points = IsotonicRegression(increasing=False, out_of_bounds="clip")
        past["Experts"] = to_points.fit_transform(past["expert_rank"], past[target_column])
        now["Experts"] = to_points.predict(now["expert_rank"])
        inputs = ["Transformer", "Experts"]
        blend = LinearRegression().fit(past[inputs], past[target_column])
        now["Blend"] = blend.predict(now[inputs])
        print(f"{season} blend weights: Transformer {blend.coef_[0]:.2f}, experts {blend.coef_[1]:.2f}")
        out.append(now)
    return pd.concat(out, ignore_index=True)


def week_scores(week, score):
    """How well one week's ordering matched what happened. Higher score = ranked higher"""
    actual = week[target_column].to_numpy()
    order = np.argsort(-score, kind="stable")
    # Start/sit choices: pairs of players the experts or we could plausibly start
    candidates = np.flatnonzero(week["candidate"].to_numpy())
    i, j = np.triu_indices(len(candidates), 1)
    i, j = candidates[i], candidates[j]
    decided = (actual[i] != actual[j]) & (score[i] != score[j])
    correct = (score[i] > score[j]) == (actual[i] > actual[j])
    return {
        "rank_corr": pd.Series(score).corr(pd.Series(actual), method="spearman"),
        "start_sit_right": correct[decided].mean(),
        "top12_points": actual[order[:12]].mean(),
        "top24_points": actual[order[:24]].mean(),
    }


def weekly_table(df, methods):
    """One row per week and method"""
    rows = []
    for (season, number), week in df.groupby(["season", "target_week"]):
        week = week.assign(candidate=(
            (week["expert_rank"].rank(method="first") <= 36)
            | (week["Transformer"].rank(method="first", ascending=False) <= 36)
        ))
        for method in methods:
            # Order experts by their actual rank, which has fewer ties than the points version
            score = -week["expert_rank"] if method == "Experts" else week[method]
            error = (week[method] - week[target_column]).abs()
            rows.append({
                "season": season, "week": number, "method": method,
                **week_scores(week, score.to_numpy()),
                "mae": error.mean(), "mae_candidates": error[week["candidate"]].mean(),
            })
    return pd.DataFrame(rows)


def compare(weekly, method, other, draws=10000):
    """Average weekly difference with a 95% range from resampling whole weeks"""
    wide = weekly.pivot(index=["season", "week"], columns="method")
    rng = np.random.default_rng(0)
    rows = {}
    for metric in ["rank_corr", "start_sit_right", "top12_points", "top24_points", "mae", "mae_candidates"]:
        diff = (wide[metric][method] - wide[metric][other]).to_numpy()
        means = rng.choice(diff, (draws, len(diff))).mean(axis=1)
        low, high = np.percentile(means, [2.5, 97.5])
        rows[metric] = {"difference": diff.mean(), "low": low, "high": high}
    return pd.DataFrame(rows).T


def main():
    history = pd.concat([load_split("train", TRAIN_SEASONS), load_split("val", [VAL_SEASON])])
    schedule = pd.read_csv(download_file("schedules", "games.csv"), low_memory=False)

    rows = add_predictions(history, range(FIRST_RANKED_SEASON, VAL_SEASON + 1))
    rows = attach_rankings(rows, load_rankings(), team_dates(schedule))
    ranked = rows[rows["expert_rank"].notna()]
    scored = add_experts_and_blend(ranked)

    weeks = scored.groupby(["season", "target_week"]).ngroups
    covered = rows[rows["season"].isin(SCORED_SEASONS)]
    print(f"\n{len(scored)} player-games over {weeks} weeks, {SCORED_SEASONS[0]}-{SCORED_SEASONS[-1]}. "
          f"{covered['expert_rank'].isna().sum()} more played but weren't ranked by the experts.\n")

    methods = ["Experts", "Transformer", "Ridge", REFERENCE, "Blend"]
    weekly = weekly_table(scored, methods)
    metrics = weekly.columns.drop(["season", "week", "method"])
    print(weekly.groupby("method")[list(metrics)].mean().loc[methods].round(3).to_string())
    print("\nStart/sit calls right, by season\n")
    print(weekly.pivot_table(index="season", columns="method", values="start_sit_right")[methods].round(3).to_string())
    for method in ["Transformer", "Blend"]:
        print(f"\n{method} minus Experts (95% range)\n")
        print(compare(weekly, method, "Experts").round(3).to_string())
    return scored, weekly


if __name__ == "__main__":
    main()
