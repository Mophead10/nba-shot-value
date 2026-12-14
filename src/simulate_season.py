"""
Simulate the rest of the season, the play-in and the playoffs: projected wins,
playoff odds and championship odds for every team.

Before running:
  1. load_nba_shots.py with LAST_SEASON = 2026 (keep FIRST_SEASON = 2006) to add
     this season's games so far, then
  2. xpts_analysis.py, so the new shots get expected points (shots_with_xp.parquet).
If 2026-27 isn't in your data (or the archive), it runs in PRESEASON mode: every
team starts 0-0 and its rating is its 2025-26 numbers, pulled toward average by how
much each stat carried over from one season to the next historically.

  Part 1  Games and final scores (reuses shots/games.parquet, downloads missing seasons)
  Part 2  Train the pre-game model on past seasons (same model as predict_games.py)
  Part 3  Team ratings for the current season, blended with last season early on
  Part 4  Simulate: remaining games -> standings -> play-in -> playoffs, N_SIMS times
  Part 5  Results table and charts
"""

# %% Part 1 - games and final scores ----------------------------------------------
import os
import tarfile
from io import BytesIO
from urllib.request import urlopen

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

pd.set_option("display.width", 200)
N_SIMS = 10_000
K = 10                   # last season counts as K games of evidence early in a season
SEASON_GAMES = 82
rng = np.random.default_rng(0)
URL = "https://github.com/shufinskiy/nba_data/raw/main/datasets/{name}_{year}.tar.xz"
WANTED = {"game_id", "gameid", "score", "scorehome", "scoreaway"}
EAST = {"ATL", "BOS", "BKN", "NJN", "CHA", "CHI", "CLE", "DET", "IND", "MIA", "MIL",
        "NYK", "ORL", "PHI", "TOR", "WAS"}


def load_final_scores(year):
    # Use scores downloaded by get_current_season.py if they're there
    local = f"shots/scores_{year}-{str(year + 1)[-2:]}.parquet"
    if os.path.exists(local):
        return pd.read_parquet(local)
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
TARGET = "2026-27"                         # the season to predict
LATEST = shots["SEASON"].max()
IN_SEASON = LATEST == TARGET               # True if some 2026-27 games are in the data
CURRENT = LATEST                           # ratings come from this season's data
print(f"Predicting {TARGET}: " + ("in-season mode, using games played so far" if IN_SEASON
      else f"preseason mode, every team starts 0-0 with ratings from {LATEST}"))

gm = shots[["SEASON", "GAME_ID", "GAME_DATE", "TEAM_ID", "HTM", "VTM"]].drop_duplicates(["GAME_ID", "TEAM_ID"])
both = pd.concat([gm[["SEASON", "TEAM_ID", "HTM"]].set_axis(["SEASON", "TEAM_ID", "abbr"], axis=1),
                  gm[["SEASON", "TEAM_ID", "VTM"]].set_axis(["SEASON", "TEAM_ID", "abbr"], axis=1)])
abbr = both.groupby(["SEASON", "TEAM_ID"])["abbr"].agg(lambda x: x.value_counts().index[0])
gm["abbr"] = pd.MultiIndex.from_frame(gm[["SEASON", "TEAM_ID"]]).map(abbr)
names = shots.groupby(["SEASON", "TEAM_ID"])["TEAM_NAME"].first()
gs = shots.groupby(["GAME_ID", "TEAM_ID"]).agg(fga=("pts", "size"), fgpts=("pts", "sum"),
                                               xpts=("xpts", "sum"))

home = gm[gm["abbr"] == gm["HTM"]][["SEASON", "GAME_ID", "GAME_DATE", "TEAM_ID"]]
away = gm[gm["abbr"] != gm["HTM"]][["GAME_ID", "TEAM_ID"]]
all_games = home.rename(columns={"TEAM_ID": "home_id"}).merge(
    away.rename(columns={"TEAM_ID": "away_id"}), on="GAME_ID")

cached = pd.read_parquet("shots/games.parquet") if os.path.exists("shots/games.parquet") else None
have = set() if cached is None else set(cached["GAME_ID"])
need = sorted(all_games.loc[~all_games["GAME_ID"].isin(have), "SEASON"].unique())
new = []
for season in need:                       # download only seasons with games not yet cached
    f = load_final_scores(int(season[:4]))
    if f is not None:
        new.append(all_games[all_games["SEASON"] == season].merge(f, on="GAME_ID"))
        print(f"{season}: scores for {len(new[-1]):,} games")
if new:
    fresh = pd.concat(new)
    hfg = gs["fgpts"].reindex(pd.MultiIndex.from_frame(fresh[["GAME_ID", "home_id"]])).values
    afg = gs["fgpts"].reindex(pd.MultiIndex.from_frame(fresh[["GAME_ID", "away_id"]])).values
    if ((fresh["h"] > fresh["a"]) == (hfg > afg)).mean() < 0.5:     # which side is home?
        fresh[["a", "h"]] = fresh[["h", "a"]].values
    keep = cached[~cached["SEASON"].isin(need)] if cached is not None else None
    games = pd.concat([keep, fresh]) if keep is not None else fresh
    games.to_parquet("shots/games.parquet", index=False)
else:
    games = cached
games = games[games["GAME_ID"].isin(all_games["GAME_ID"])].copy()
games["home_win"] = (games["h"] > games["a"]).astype(int)

# %% Part 2 - pre-game model (trained on finished seasons) ------------------------------
def side(team_col, opp_col, pts_for, pts_against, is_home):
    d = games[["SEASON", "GAME_ID", "GAME_DATE", team_col, opp_col, pts_for, pts_against]].copy()
    d.columns = ["SEASON", "GAME_ID", "GAME_DATE", "TEAM_ID", "OPP_ID", "pf", "pa"]
    d["is_home"] = is_home
    d[["fga", "fgpts", "xpts"]] = gs.reindex(pd.MultiIndex.from_frame(d[["GAME_ID", "TEAM_ID"]])).values
    d[["o_fga", "o_fgpts", "o_xpts"]] = gs.reindex(pd.MultiIndex.from_frame(d[["GAME_ID", "OPP_ID"]])).values
    return d


long = pd.concat([side("home_id", "away_id", "h", "a", 1),
                  side("away_id", "home_id", "a", "h", 0)]).dropna()
long = long.sort_values(["TEAM_ID", "GAME_DATE"]).reset_index(drop=True)
long["win"] = (long["pf"] > long["pa"]).astype(int)
long["margin"] = long["pf"] - long["pa"]
SUMS = ["win", "margin", "fga", "fgpts", "xpts", "o_fga", "o_fgpts", "o_xpts"]
g = long.groupby(["SEASON", "TEAM_ID"])
prior = g[SUMS].cumsum() - long[SUMS]
prior["n"] = g.cumcount()


def rates(p):
    n = p["n"].replace(0, np.nan)
    return pd.DataFrame({
        "win_pct": p["win"] / n - 0.5,
        "pt_margin": p["margin"] / n,
        "quality": 100 * (p["xpts"] / p["fga"] - p["o_xpts"] / p["o_fga"]),
        "making": 100 * ((p["fgpts"] - p["xpts"]) / p["fga"] - (p["o_fgpts"] - p["o_xpts"]) / p["o_fga"]),
    })


FEATS = ["win_pct", "pt_margin", "quality", "making"]
full = long.groupby(["SEASON", "TEAM_ID"])[SUMS].sum()
full["n"] = long.groupby(["SEASON", "TEAM_ID"]).size()
seasons = sorted(long["SEASON"].unique())
last = rates(full).reset_index()
last["SEASON"] = last["SEASON"].map(dict(zip(seasons[:-1], seasons[1:])))
prev = long[["SEASON", "TEAM_ID"]].merge(last, on=["SEASON", "TEAM_ID"], how="left")[FEATS].fillna(0)
cur = rates(prior)
n = prior["n"].values[:, None]
long[FEATS] = (np.nan_to_num(cur[FEATS].values) * n + prev.values * K) / (n + K)
long["rest"] = g["GAME_DATE"].diff().dt.days.clip(upper=4).fillna(4)
long["b2b"] = (long["rest"] == 1).astype(int)

h = long[long["is_home"] == 1].set_index("GAME_ID")
a = long[long["is_home"] == 0].set_index("GAME_ID")
X = pd.DataFrame(index=h.index)
for f in FEATS:
    X[f + "_diff"] = h[f] - a[f]
X["home_b2b"], X["away_b2b"], X["rest_diff"] = h["b2b"], a["b2b"], h["rest"] - a["rest"]
X = X.join(games.set_index("GAME_ID")[["SEASON", "home_win"]]).dropna()
COLS = [f + "_diff" for f in FEATS] + ["home_b2b", "away_b2b", "rest_diff"]

train = X[X["SEASON"] != TARGET]           # every finished season
scaler = StandardScaler().fit(train[COLS])
model = LogisticRegression(max_iter=2000).fit(scaler.transform(train[COLS]), train["home_win"])
print(f"Model trained on {len(train):,} games from finished seasons.")

# %% Part 3 - team ratings -----------------------------------------------------------------
cur_full = full.xs(CURRENT, level="SEASON")
cur_rates = rates(cur_full)
if IN_SEASON:
    # This season so far, blended with last season: (n*now + K*last) / (n + K)
    prev_rates = rates(full.xs(seasons[-2], level="SEASON")).reindex(cur_rates.index).fillna(0) \
        if len(seasons) > 1 else cur_rates * 0
    ng = cur_full["n"].values[:, None]
    ratings = pd.DataFrame((cur_rates[FEATS].fillna(0).values * ng + prev_rates[FEATS].values * K) / (ng + K),
                           index=cur_rates.index, columns=FEATS)
    W0 = cur_full["win"].reindex(ratings.index).values.astype(int)
    G0 = cur_full["n"].reindex(ratings.index).values.astype(int)
else:
    # Preseason: last season's numbers, pulled toward average by how much each stat
    # actually carries over. For each stat, fit next = b * this (all stats average 0
    # across the league), using every pair of consecutive seasons.
    all_rates = rates(full).reset_index()
    nxt = all_rates.copy()
    nxt["SEASON"] = nxt["SEASON"].map(dict(zip(seasons[1:], seasons[:-1])))
    pairs_yy = all_rates.merge(nxt, on=["SEASON", "TEAM_ID"], suffixes=("", "_next")).dropna()
    carry = {f: (pairs_yy[f] * pairs_yy[f + "_next"]).sum() / (pairs_yy[f] ** 2).sum() for f in FEATS}
    print("Year-to-year carry-over (1 = fully repeats, 0 = none):",
          {f: round(b, 2) for f, b in carry.items()})
    ratings = cur_rates[FEATS].fillna(0) * pd.Series(carry)
    W0 = np.zeros(len(ratings), dtype=int)
    G0 = np.zeros(len(ratings), dtype=int)

team_ids = ratings.index.to_numpy()
T = len(team_ids)
team_name = names.xs(CURRENT).reindex(team_ids).values
team_abbr = abbr.xs(CURRENT).reindex(team_ids).values
is_east = np.isin(team_abbr, list(EAST))

# P(home team i beats away team j) for every pair, with normal rest
pairs = pd.DataFrame([{**{f + "_diff": ratings.iloc[i][f] - ratings.iloc[j][f] for f in FEATS},
                       "home_b2b": 0, "away_b2b": 0, "rest_diff": 0}
                      for i in range(T) for j in range(T)])
P = model.predict_proba(scaler.transform(pairs[COLS]))[:, 1].reshape(T, T)
np.fill_diagonal(P, 0.5)

# Best-of-7 series win probability for the team with home court (games 1,2,5,7 at home)
HOME_GAMES = [1, 1, 0, 0, 1, 0, 1]


def series_prob(i, j):
    ph, pa = P[i, j], 1 - P[j, i]                 # i wins at home / i wins on the road
    probs = {(0, 0): 1.0}
    win = 0.0
    for game in range(7):
        nxt = {}
        for (wi, wj), pr in probs.items():
            p = ph if HOME_GAMES[game] else pa
            for (di, dj, q) in [(1, 0, p), (0, 1, 1 - p)]:
                st = (wi + di, wj + dj)
                if st[0] == 4:
                    win += pr * q
                elif st[1] < 4:
                    nxt[st] = nxt.get(st, 0) + pr * q
        probs = nxt
    return win


SERIES = np.array([[series_prob(i, j) if i != j else 0.5 for j in range(T)] for i in range(T)])

# %% Part 4 - simulate ------------------------------------------------------------------------
remaining = np.clip(SEASON_GAMES - G0, 0, None)
print(f"{TARGET}: {G0.mean():.0f} games played per team, simulating {remaining.sum() // 2:,} "
      f"remaining games x {N_SIMS:,} seasons")
slots = np.repeat(np.arange(T), remaining)
if len(slots) % 2:
    slots = slots[:-1]

final_wins = np.zeros((N_SIMS, T))
made_playoffs, conf_finals, finals, champion = (np.zeros(T) for _ in range(4))


def play_series(hi, lo):
    return hi if rng.random() < SERIES[hi, lo] else lo


def bracket(seeds):
    """seeds: team indices 1..8 in order. Returns the conference champion."""
    s = seeds
    r1 = [play_series(s[0], s[7]), play_series(s[3], s[4]), play_series(s[1], s[6]), play_series(s[2], s[5])]
    r2 = []
    for x, y in [(r1[0], r1[1]), (r1[2], r1[3])]:
        hi, lo = (x, y) if list(s).index(x) < list(s).index(y) else (y, x)
        r2.append(play_series(hi, lo))
    for t in r2:
        conf_finals[t] += 1
    x, y = r2
    hi, lo = (x, y) if list(s).index(x) < list(s).index(y) else (y, x)
    return play_series(hi, lo)


for sim in range(N_SIMS):
    wins = W0.astype(float).copy()
    if len(slots):
        perm = rng.permutation(slots)
        t1, t2 = perm[0::2], perm[1::2].copy()
        same = t1 == t2                                     # avoid a team playing itself
        t2[same] = (t1[same] + rng.integers(1, T, same.sum())) % T
        flip = rng.random(len(t1)) < 0.5                    # random home team
        hm, aw = np.where(flip, t1, t2), np.where(flip, t2, t1)
        home_won = rng.random(len(hm)) < P[hm, aw]
        np.add.at(wins, np.where(home_won, hm, aw), 1)
    final_wins[sim] = wins
    order_key = wins + rng.random(T) * 0.01                 # random tiebreaks
    conf_champs = []
    for conf in (is_east, ~is_east):
        idx = np.where(conf)[0]
        ranked = idx[np.argsort(-order_key[idx])]
        top6 = list(ranked[:6])
        s7, s8, s9, s10 = ranked[6:10]
        # play-in: 7v8 winner is the 7 seed; loser hosts the 9v10 winner for the 8 seed
        w78 = s7 if rng.random() < P[s7, s8] else s8
        l78 = s8 if w78 == s7 else s7
        w910 = s9 if rng.random() < P[s9, s10] else s10
        eighth = l78 if rng.random() < P[l78, w910] else w910
        seeds = top6 + [w78, eighth]
        made_playoffs[seeds] += 1
        conf_champs.append(bracket(seeds))
    e, w = conf_champs
    finals[[e, w]] += 1
    hi, lo = (e, w) if order_key[e] > order_key[w] else (w, e)    # better record has home court
    champion[play_series(hi, lo)] += 1

# %% Part 5 - results ----------------------------------------------------------------------
res = pd.DataFrame({
    "team": team_name, "conf": np.where(is_east, "East", "West"),
    "record now": [f"{w}-{g - w}" for w, g in zip(W0, G0)],
    "last season W": cur_full["win"].reindex(team_ids).values if not IN_SEASON else np.nan,
    "proj W": final_wins.mean(axis=0),
    "W 10th pct": np.percentile(final_wins, 10, axis=0),
    "W 90th pct": np.percentile(final_wins, 90, axis=0),
    "playoffs %": 100 * made_playoffs / N_SIMS,
    "conf finals %": 100 * conf_finals / N_SIMS,
    "finals %": 100 * finals / N_SIMS,
    "title %": 100 * champion / N_SIMS,
}).sort_values("title %", ascending=False)
print(f"\n{TARGET} projections ({N_SIMS:,} simulations):")
print(res.round(1).to_string(index=False))

top = res.head(10).iloc[::-1]
fig, ax = plt.subplots(figsize=(8, 5))
ax.barh(top["team"], top["title %"], color="#2a78d6", height=0.6)
for y_pos, v in enumerate(top["title %"]):
    ax.text(v + 0.4, y_pos, f"{v:.0f}%", va="center", fontsize=9, color="#333333")
ax.set_xlabel("Championship probability (%)")
ax.set_title(f"{TARGET} title odds", loc="left", fontweight="bold")
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="x", color="#e5e5e5")
ax.set_axisbelow(True)
plt.tight_layout()
plt.show()

fig, axes = plt.subplots(1, 2, figsize=(13, 6), sharex=True)
for ax, conf in zip(axes, ["East", "West"]):
    d = res[res["conf"] == conf].sort_values("proj W")
    y = np.arange(len(d))
    ax.hlines(y, d["W 10th pct"], d["W 90th pct"], color="#9ec1ea", linewidth=4)
    ax.scatter(d["proj W"], y, color="#2a78d6", s=30, zorder=3)
    ax.set_yticks(y, d["team"], fontsize=9)
    ax.set_title(f"{conf}: projected wins (bar = 10th to 90th percentile)", loc="left",
                 fontweight="bold", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", color="#e5e5e5")
    ax.set_xlabel("Wins")
plt.tight_layout()
plt.show()
