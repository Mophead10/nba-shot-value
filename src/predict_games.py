"""
Predict NBA game winners before tip-off.
Run in Colab after xpts_analysis.py (reads shots/shots_with_xp.parquet).

  Part 1  Every game with its final score (cached to shots/games.parquet;
          the first run downloads play-by-play scores, ~5-10 min)
  Part 2  Pre-game features: each team's season-to-date stats using ONLY earlier games
  Part 3  Train on 2006-07 .. 2024-25, test on 2025-26, compare with simple baselines
  Part 4  Accuracy by point in the season
  Part 5  Predict any matchup with the latest team stats
"""

# %% Part 1 - games and final scores ------------------------------------------------
import os
import tarfile
from io import BytesIO
from urllib.request import urlopen

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.preprocessing import StandardScaler

pd.set_option("display.width", 200)
URL = "https://github.com/shufinskiy/nba_data/raw/main/datasets/{name}_{year}.tar.xz"
WANTED = {"game_id", "gameid", "score", "scorehome", "scoreaway"}


def load_final_scores(year):
    """Final score of every regular-season game. Columns: GAME_ID, a, h (the two sides)."""
    for name in ["nbastatsv3", "nbastats"]:
        try:
            with urlopen(URL.format(name=name, year=year)) as r:
                raw = r.read()
        except Exception:
            continue
        with tarfile.open(fileobj=BytesIO(raw), mode="r:xz") as tar:
            member = [m for m in tar.getmembers() if m.name.endswith(".csv")][0]
            p = pd.read_csv(tar.extractfile(member), low_memory=False,
                            usecols=lambda c: c.lower() in WANTED)
        cols = {c.lower(): c for c in p.columns}
        gid = cols.get("gameid") or cols.get("game_id")
        if "scorehome" in cols:
            g = pd.DataFrame({"GAME_ID": p[gid], "a": p[cols["scoreaway"]], "h": p[cols["scorehome"]]})
        else:
            s = p[cols["score"]].dropna().astype(str).str.split(" - ", expand=True)
            g = pd.DataFrame({"GAME_ID": p.loc[s.index, gid], "a": s[0], "h": s[1]})
        g = g.apply(pd.to_numeric, errors="coerce").dropna()
        return g.groupby("GAME_ID")[["a", "h"]].max().reset_index()
    print(f"  no play-by-play file found for {year}")
    return None


shots = pd.read_parquet("shots/shots_with_xp.parquet",
                        columns=["SEASON", "GAME_ID", "GAME_DATE", "TEAM_ID", "TEAM_NAME",
                                 "HTM", "VTM", "pts", "xpts"])
shots["GAME_ID"] = pd.to_numeric(shots["GAME_ID"])
shots["GAME_DATE"] = pd.to_datetime(shots["GAME_DATE"].astype(str))

# Team names and abbreviations per season (a team's own abbreviation is in all its games)
gm = shots[["SEASON", "GAME_ID", "GAME_DATE", "TEAM_ID", "HTM", "VTM"]].drop_duplicates(["GAME_ID", "TEAM_ID"])
both = pd.concat([gm[["SEASON", "TEAM_ID", "HTM"]].set_axis(["SEASON", "TEAM_ID", "abbr"], axis=1),
                  gm[["SEASON", "TEAM_ID", "VTM"]].set_axis(["SEASON", "TEAM_ID", "abbr"], axis=1)])
abbr = both.groupby(["SEASON", "TEAM_ID"])["abbr"].agg(lambda x: x.value_counts().index[0])
gm["abbr"] = pd.MultiIndex.from_frame(gm[["SEASON", "TEAM_ID"]]).map(abbr)
names = shots.groupby(["SEASON", "TEAM_ID"])["TEAM_NAME"].first()

# Shot totals for each team in each game
gs = shots.groupby(["GAME_ID", "TEAM_ID"]).agg(fga=("pts", "size"), fgpts=("pts", "sum"),
                                               xpts=("xpts", "sum"))

if os.path.exists("shots/games.parquet"):
    games = pd.read_parquet("shots/games.parquet")
else:
    home = gm[gm["abbr"] == gm["HTM"]][["SEASON", "GAME_ID", "GAME_DATE", "TEAM_ID"]]
    away = gm[gm["abbr"] != gm["HTM"]][["GAME_ID", "TEAM_ID"]]
    games = home.rename(columns={"TEAM_ID": "home_id"}).merge(
        away.rename(columns={"TEAM_ID": "away_id"}), on="GAME_ID")
    scores = []
    for year in sorted(shots["SEASON"].str[:4].astype(int).unique()):
        f = load_final_scores(year)
        if f is not None:
            scores.append(f)
            print(f"{year}-{str(year + 1)[-2:]}: {len(f):,} games")
    games = games.merge(pd.concat(scores), on="GAME_ID")
    # Which side of the score is home? The FG-points leader usually wins.
    hfg = gs["fgpts"].reindex(pd.MultiIndex.from_frame(games[["GAME_ID", "home_id"]])).values
    afg = gs["fgpts"].reindex(pd.MultiIndex.from_frame(games[["GAME_ID", "away_id"]])).values
    if ((games["h"] > games["a"]) == (hfg > afg)).mean() < 0.5:
        games[["a", "h"]] = games[["h", "a"]].values
    games.to_parquet("shots/games.parquet", index=False)

games["home_win"] = (games["h"] > games["a"]).astype(int)
print(f"{len(games):,} games. Home teams won {games['home_win'].mean():.1%}.")

# %% Part 2 - pre-game features -------------------------------------------------------
# One row per team per game, with that game's stats for and against
def side(team_col, opp_col, pts_for, pts_against, is_home):
    d = games[["SEASON", "GAME_ID", "GAME_DATE", team_col, opp_col, pts_for, pts_against]].copy()
    d.columns = ["SEASON", "GAME_ID", "GAME_DATE", "TEAM_ID", "OPP_ID", "pf", "pa"]
    d["is_home"] = is_home
    own = gs.reindex(pd.MultiIndex.from_frame(d[["GAME_ID", "TEAM_ID"]]))
    opp = gs.reindex(pd.MultiIndex.from_frame(d[["GAME_ID", "OPP_ID"]]))
    d[["fga", "fgpts", "xpts"]] = own.values
    d[["o_fga", "o_fgpts", "o_xpts"]] = opp.values
    return d


long = pd.concat([side("home_id", "away_id", "h", "a", 1),
                  side("away_id", "home_id", "a", "h", 0)]).dropna()
long = long.sort_values(["TEAM_ID", "GAME_DATE"]).reset_index(drop=True)
long["win"] = (long["pf"] > long["pa"]).astype(int)
long["margin"] = long["pf"] - long["pa"]

# Season-to-date totals BEFORE each game: cumulative sum minus the current game
SUMS = ["win", "margin", "fga", "fgpts", "xpts", "o_fga", "o_fgpts", "o_xpts"]
g = long.groupby(["SEASON", "TEAM_ID"])
prior = g[SUMS].cumsum() - long[SUMS]
prior["n"] = g.cumcount()                                   # games played before this one


def rates(p):
    """Turn totals into per-game / per-100-shot rates (NaN when no games yet)."""
    n = p["n"].replace(0, np.nan)
    return pd.DataFrame({
        "win_pct": p["win"] / n - 0.5,                                       # vs. .500
        "pt_margin": p["margin"] / n,                                        # per game
        "quality": 100 * (p["xpts"] / p["fga"] - p["o_xpts"] / p["o_fga"]),  # per 100 shots
        "making": 100 * ((p["fgpts"] - p["xpts"]) / p["fga"]
                         - (p["o_fgpts"] - p["o_xpts"]) / p["o_fga"]),
    })


cur = rates(prior)
FEATS = list(cur.columns)

# Early-season fix: blend with last season's full-season numbers, worth K games.
# With n games played: feature = (n * this season + K * last season) / (n + K)
K = 10
full = long.groupby(["SEASON", "TEAM_ID"])[SUMS].sum()
full["n"] = long.groupby(["SEASON", "TEAM_ID"]).size()
last = rates(full).reset_index()
seasons = sorted(long["SEASON"].unique())
last["SEASON"] = last["SEASON"].map(dict(zip(seasons[:-1], seasons[1:])))   # shift forward a year
prev = long[["SEASON", "TEAM_ID"]].merge(last, on=["SEASON", "TEAM_ID"], how="left")[FEATS]
prev = prev.fillna(0)                                      # no history -> league average
n = prior["n"].values[:, None]
long[FEATS] = (np.nan_to_num(cur[FEATS].values) * n + prev.values * K) / (n + K)
long["games_played"] = prior["n"]

# Rest: days since the team's previous game (capped at 4; season openers = 4)
long["rest"] = g["GAME_DATE"].diff().dt.days.clip(upper=4).fillna(4)
long["b2b"] = (long["rest"] == 1).astype(int)

# Back to one row per game: home minus away
h = long[long["is_home"] == 1].set_index("GAME_ID")
a = long[long["is_home"] == 0].set_index("GAME_ID")
X = pd.DataFrame(index=h.index)
for f in FEATS:
    X[f + "_diff"] = h[f] - a[f]
X["home_b2b"], X["away_b2b"] = h["b2b"], a["b2b"]
X["rest_diff"] = h["rest"] - a["rest"]
X = X.join(games.set_index("GAME_ID")[["SEASON", "home_win"]])
X["games_played"] = np.minimum(h["games_played"], a["games_played"])
X = X.dropna()

# %% Part 3 - train, test, compare -----------------------------------------------------
LATEST = X["SEASON"].max()
train, test = X[X["SEASON"] != LATEST], X[X["SEASON"] == LATEST]
REST = ["home_b2b", "away_b2b", "rest_diff"]
MODELS = {
    "Record + point margin (no shot data)": ["win_pct_diff", "pt_margin_diff"] + REST,
    "Shot data only (quality + making)": ["quality_diff", "making_diff"] + REST,
    "Everything": [f + "_diff" for f in FEATS] + REST,
}

rows = [("Always pick the home team", (test["home_win"] == 1).mean(), np.nan, np.nan),
        ("Pick the better record (tie -> home)",
         ((test["win_pct_diff"] >= 0).astype(int) == test["home_win"]).mean(), np.nan, np.nan)]
fitted = {}
for name, cols in MODELS.items():
    sc = StandardScaler().fit(train[cols])
    m = LogisticRegression(max_iter=2000).fit(sc.transform(train[cols]), train["home_win"])
    p = m.predict_proba(sc.transform(test[cols]))[:, 1]
    test = test.assign(**{name: p})
    fitted[name] = (cols, sc, m)
    rows.append((name, ((p > 0.5) == test["home_win"]).mean(),
                 log_loss(test["home_win"], p), brier_score_loss(test["home_win"], p)))

print(f"\nPredicting {LATEST} games before tip-off ({len(test):,} games, trained on {len(train):,}):")
print(pd.DataFrame(rows, columns=["model", "accuracy", "log loss", "Brier"])
      .set_index("model").round(3).to_string())

cols, sc, m = fitted["Everything"]
print("\nStandardized coefficients, 'Everything' model (log-odds of a home win per 1 SD):")
print(f"  {'home court (intercept)':<22} {m.intercept_[0]:+.3f}")
for c, b in sorted(zip(cols, m.coef_[0]), key=lambda x: -abs(x[1])):
    print(f"  {c:<22} {b:+.3f}")

# %% Part 4 - accuracy through the season ------------------------------------------------
bins = [0, 5, 10, 20, 40, 60, 90]
labels = ["0-4", "5-9", "10-19", "20-39", "40-59", "60+"]
test = test.assign(stage=pd.cut(test["games_played"], bins=bins, labels=labels, right=False))
best = "Everything"
acc = test.groupby("stage", observed=True).apply(
    lambda d: pd.Series({"accuracy": ((d[best] > 0.5) == d["home_win"]).mean(),
                         "home baseline": d["home_win"].mean(), "games": len(d)}))
print(f"\nAccuracy by games already played (fewer of the two teams), {LATEST}:")
print(acc.round(3).to_string())

fig, ax = plt.subplots(figsize=(8, 4.5))
ax.plot(acc.index.astype(str), 100 * acc["accuracy"], marker="o", markersize=6, linewidth=2,
        color="#2a78d6", label="Model ('Everything')")
ax.plot(acc.index.astype(str), 100 * acc["home baseline"], marker="o", markersize=6, linewidth=2,
        color="#888888", linestyle="--", label="Always pick home team")
for x_pos, v in enumerate(100 * acc["accuracy"]):
    ax.annotate(f"{v:.0f}%", (x_pos, v), xytext=(0, 7), textcoords="offset points",
                ha="center", fontsize=9, color="#333333")
ax.set(xlabel="Games already played", ylabel="% of games picked correctly")
ax.set_title(f"Pre-game accuracy through the {LATEST} season", loc="left", fontweight="bold")
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="y", color="#e5e5e5")
ax.legend(frameon=False)
plt.tight_layout()
plt.show()

# %% Part 5 - predict any matchup ---------------------------------------------------------
# Each team's full-season numbers from the latest season
season_end = rates(full.xs(LATEST, level="SEASON")).reset_index()
season_end["team"] = season_end["TEAM_ID"].map(names.xs(LATEST))


def predict_matchup(home_team, away_team, home_rest=2, away_rest=2):
    cols, sc, m = fitted["Everything"]
    hrow = season_end[season_end["team"] == home_team]
    arow = season_end[season_end["team"] == away_team]
    if hrow.empty or arow.empty:
        print("Team not found. Options:", sorted(season_end["team"]))
        return
    x = {f + "_diff": hrow[f].iloc[0] - arow[f].iloc[0] for f in FEATS}
    x.update(home_b2b=int(home_rest == 1), away_b2b=int(away_rest == 1),
             rest_diff=min(home_rest, 4) - min(away_rest, 4))
    p = m.predict_proba(sc.transform(pd.DataFrame([x])[cols]))[0, 1]
    print(f"{away_team} at {home_team} (using {LATEST} stats): "
          f"{home_team} {p:.0%}, {away_team} {1 - p:.0%}")


print("\nTeams:", sorted(season_end["team"]))
t_sorted = sorted(season_end["team"])
predict_matchup(t_sorted[0], t_sorted[1])          # try: predict_matchup("Boston Celtics", "Denver Nuggets")
