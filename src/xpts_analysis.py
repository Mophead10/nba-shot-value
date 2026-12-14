"""
xPts model + player analysis. Run in Colab after load_nba_shots.py
(reads shots/all_shots.parquet). Each "# %%" block can be its own Colab cell.

  Part 1  Features
  Part 2  Model comparison on 2025-26: baseline vs logistic vs gradient boosting
  Part 3  Calibration plot
  Part 4  Out-of-sample xP for every shot (grouped cross-validation by season)
  Part 5  Points above expected (PAE): season and career leaderboards
  Part 6  Is PAE a skill? Year-to-year correlation + split-half reliability
  Part 7  Shot chart: where a player beats the model

Runtime on Colab: roughly 10-20 minutes, mostly Part 4.
"""

# %% Part 1 - features ---------------------------------------------------------
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

BLUE, ORANGE, AQUA, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#888888"

df = pd.read_parquet("shots/all_shots.parquet")
df = df[df["SHOT_ZONE_BASIC"] != "Backcourt"].reset_index(drop=True)   # drop heaves

df["dist"] = (np.hypot(df["LOC_X"], df["LOC_Y"]) / 10).clip(upper=40)
df["angle"] = np.degrees(np.arctan2(df["LOC_X"].abs(), df["LOC_Y"]))
df["is_three"] = df["SHOT_TYPE"].str.startswith("3").astype(int)
df["value"] = np.where(df["is_three"] == 1, 3, 2)
df["secs_left"] = df["MINUTES_REMAINING"] * 60 + df["SECONDS_REMAINING"]
df["season_year"] = df["SEASON"].str[:4].astype(int)

# ACTION_TYPE has ~70 labels; keep the 30 most common, lump the rest as "Other"
top_actions = df["ACTION_TYPE"].value_counts().index[:30]
df["action"] = df["ACTION_TYPE"].where(df["ACTION_TYPE"].isin(top_actions), "Other")
df["action_code"] = df["action"].astype("category").cat.codes

# Trees can use raw coordinates and the action label directly
GB_FEATURES = ["LOC_X", "LOC_Y", "dist", "angle", "is_three", "action_code",
               "PERIOD", "secs_left", "season_year"]
CATEGORICAL = [f == "action_code" for f in GB_FEATURES]

# Logistic regression needs hand-built features (same idea as shot_regression.py)
action = df["ACTION_TYPE"].str.lower()
df["dist_sq"] = df["dist"] ** 2
df["is_dunk"] = action.str.contains("dunk").astype(int)
df["is_layup"] = action.str.contains("layup|finger roll").astype(int)
df["is_pullup"] = action.str.contains("pullup|pull-up|step back|fadeaway").astype(int)
LR_FEATURES = ["dist", "dist_sq", "angle", "is_three", "is_dunk", "is_layup",
               "is_pullup", "season_year"]

y = df["SHOT_MADE_FLAG"].values
print(f"{len(df):,} shots, {df['SEASON'].nunique()} seasons")


def make_gb():
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1,
                                          max_leaf_nodes=63, min_samples_leaf=200,
                                          categorical_features=CATEGORICAL,
                                          random_state=0)


# %% Part 2 - model comparison on a held-out season ------------------------------
test = (df["SEASON"] == "2025-26").values
y_tr, y_te = y[~test], y[test]

# Baseline: league FG% for 2s and 3s
rate = pd.Series(y_tr).groupby(df.loc[~test, "is_three"].values).mean()
p_base = df.loc[test, "is_three"].map(rate).values

scaler = StandardScaler().fit(df.loc[~test, LR_FEATURES])
lr = LogisticRegression(max_iter=1000).fit(scaler.transform(df.loc[~test, LR_FEATURES]), y_tr)
p_lr = lr.predict_proba(scaler.transform(df.loc[test, LR_FEATURES]))[:, 1]

gb = make_gb().fit(df.loc[~test, GB_FEATURES], y_tr)
p_gb = gb.predict_proba(df.loc[test, GB_FEATURES])[:, 1]

results = pd.DataFrame(
    [(name, log_loss(y_te, p), brier_score_loss(y_te, p), roc_auc_score(y_te, p))
     for name, p in [("Baseline (2PT/3PT %)", p_base), ("Logistic regression", p_lr),
                     ("Gradient boosting", p_gb)]],
    columns=["model", "log loss", "Brier", "AUC"]).set_index("model").round(4)
print("Test season 2025-26 (lower log loss / Brier is better, higher AUC is better):")
print(results)

# %% Part 3 - calibration plot ---------------------------------------------------
fig, ax = plt.subplots(figsize=(6, 6))
ax.plot([0, 1], [0, 1], color=GRAY, linestyle="--", linewidth=1, label="Perfect calibration")
for name, p, color in [("Logistic regression", p_lr, ORANGE), ("Gradient boosting", p_gb, BLUE)]:
    bins = pd.qcut(p, 20, duplicates="drop")
    cal = pd.DataFrame({"p": p, "y": y_te}).groupby(bins, observed=True).mean()
    ax.plot(cal["p"], cal["y"], marker="o", markersize=5, linewidth=2, color=color, label=name)
ax.set(xlabel="Predicted make probability", ylabel="Actual make rate",
       xlim=(0, 1), ylim=(0, 1))
ax.set_title("Calibration on 2025-26 shots", loc="left", fontweight="bold")
ax.grid(color="#e5e5e5")
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False)
plt.tight_layout()
plt.show()

# %% Part 4 - out-of-sample predictions for every shot ---------------------------
# Each season is predicted by a model that never saw that season (5 folds of ~4
# seasons). This keeps PAE honest: a player's own makes never train his baseline.
df["xp"] = np.nan
for i, (tr, te) in enumerate(GroupKFold(n_splits=5).split(df, y, groups=df["SEASON"])):
    model = make_gb().fit(df.loc[tr, GB_FEATURES], y[tr])
    df.loc[te, "xp"] = model.predict_proba(df.loc[te, GB_FEATURES])[:, 1]
    print(f"fold {i + 1}/5 done")

df["xpts"] = df["xp"] * df["value"]
df["pts"] = df["SHOT_MADE_FLAG"] * df["value"]
df.to_parquet("shots/shots_with_xp.parquet", index=False)   # save so you don't redo Part 4

# %% Part 5 - points above expected (PAE) leaderboards ----------------------------
def pae_table(frame, by, min_fga):
    t = frame.groupby(by).agg(fga=("pts", "size"), pts=("pts", "sum"), xpts=("xpts", "sum"),
                              fg=("SHOT_MADE_FLAG", "mean"), xfg=("xp", "mean"))
    t = t[t["fga"] >= min_fga].copy()
    t["pae_per_100"] = 100 * (t["pts"] - t["xpts"]) / t["fga"]
    return t.sort_values("pae_per_100", ascending=False)


season_pae = pae_table(df, ["PLAYER_NAME", "SEASON"], min_fga=300)
career_pae = pae_table(df, "PLAYER_NAME", min_fga=3000)

latest = season_pae.xs("2025-26", level="SEASON")
print("2025-26 top 10 (min 300 FGA), points above expected per 100 shots:")
print(latest.head(10).round(3))
print("\nCareer top 15, 2006-2026 (min 3000 FGA):")
print(career_pae.head(15).round(3))
print("\nShot-difficulty check: who takes the hardest shots? (lowest expected FG%)")
print(latest.sort_values("xfg").head(10)[["fga", "xfg", "fg", "pae_per_100"]].round(3))

# %% Part 6 - is shooting above expected a stable skill? -------------------------
# (a) Year-to-year: does a player's PAE in season t predict season t+1?
s = season_pae.reset_index()
s["year"] = s["SEASON"].str[:4].astype(int)
s["fg_raw"] = s["fg"]
s["year_next"] = s["year"] + 1
nxt = s.merge(s, left_on=["PLAYER_NAME", "year_next"],
              right_on=["PLAYER_NAME", "year"], suffixes=("", "_next"))
print(f"Player-season pairs: {len(nxt):,}")
for metric in ["pae_per_100", "fg_raw"]:
    r = np.corrcoef(nxt[metric], nxt[f"{metric}_next"])[0, 1]
    print(f"  year-to-year correlation of {metric:<12}: r = {r:.3f}")
# Raw FG% is partly 'which shots you take' (very stable); PAE strips that out,
# so its correlation is the cleaner measure of repeatable shooting skill.

# (b) Split-half reliability: within each player-season, compare PAE on odd vs even
#     shots. Spearman-Brown then gives the number of shots needed for reliability 0.5:
#     if reliability is r at n shots, it reaches 0.5 at n * (1 - r) / r shots.
d = df.sort_values(["PLAYER_NAME", "SEASON", "GAME_DATE", "GAME_EVENT_ID"]).copy()
d["half"] = d.groupby(["PLAYER_NAME", "SEASON"]).cumcount() % 2
d["resid"] = d["pts"] - d["xpts"]
halves = d.groupby(["PLAYER_NAME", "SEASON", "half"])["resid"].mean().unstack()
counts = d.groupby(["PLAYER_NAME", "SEASON"]).size()
halves = halves[counts.reindex(halves.index) >= 300]
r_half = halves[0].corr(halves[1])
r_full = 2 * r_half / (1 + r_half)                      # Spearman-Brown, full season
n_avg = counts[counts >= 300].mean()
n50 = n_avg * (1 - r_full) / r_full if r_full > 0 else np.inf
print(f"\nSplit-half r = {r_half:.3f} -> full-season reliability = {r_full:.3f} "
      f"(avg {n_avg:.0f} FGA)")
print(f"Shots needed before PAE is half signal, half noise: about {n50:,.0f}")

fig, ax = plt.subplots(figsize=(6.5, 6))
ax.scatter(nxt["pae_per_100"], nxt["pae_per_100_next"], s=10, alpha=0.35, color=BLUE,
           edgecolor="none")
b = np.polyfit(nxt["pae_per_100"], nxt["pae_per_100_next"], 1)
xs = np.linspace(nxt["pae_per_100"].min(), nxt["pae_per_100"].max(), 50)
ax.plot(xs, np.polyval(b, xs), color=ORANGE, linewidth=2,
        label=f"slope {b[0]:.2f}  (1 = fully repeatable, 0 = pure noise)")
ax.axhline(0, color=GRAY, linewidth=0.8)
ax.axvline(0, color=GRAY, linewidth=0.8)
ax.set(xlabel="PAE per 100 shots, season t", ylabel="PAE per 100 shots, season t+1")
ax.set_title("Does shooting above expected repeat?", loc="left", fontweight="bold")
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, loc="upper left")
plt.tight_layout()
plt.show()


# %% Part 7 - shot chart: where does a player beat the model? --------------------
def draw_court(ax):
    kw = dict(color="#444444", linewidth=1, fill=False)
    ax.add_patch(plt.Circle((0, 0), 7.5, **kw))                       # hoop
    ax.add_patch(plt.Rectangle((-80, -47.5), 160, 190, **kw))         # paint
    ax.add_patch(plt.Circle((0, 142.5), 60, **kw))                    # free-throw circle
    ax.plot([-220, -220], [-47.5, 92.5], color="#444444", linewidth=1)  # corner 3s
    ax.plot([220, 220], [-47.5, 92.5], color="#444444", linewidth=1)
    t = np.linspace(np.arccos(220 / 237.5), np.pi - np.arccos(220 / 237.5), 100)
    ax.plot(237.5 * np.cos(t), 237.5 * np.sin(t), color="#444444", linewidth=1)  # arc
    ax.set_xlim(-250, 250)
    ax.set_ylim(-47.5, 350)
    ax.set_aspect("equal")
    ax.axis("off")


def shot_chart(player, season=None):
    p = df[df["PLAYER_NAME"] == player]
    if season:
        p = p[p["SEASON"] == season]
    p = p[p["LOC_Y"] < 350]
    fig, ax = plt.subplots(figsize=(7, 6))
    hb = ax.hexbin(p["LOC_X"], p["LOC_Y"], C=p["pts"] - p["xpts"], reduce_C_function=np.mean,
                   gridsize=22, extent=(-250, 250, -47.5, 350),
                   mincnt=6 if season else 15,       # hide spots with too few shots
                   cmap="RdBu_r", vmin=-0.5, vmax=0.5)
    draw_court(ax)
    cb = fig.colorbar(hb, ax=ax, shrink=0.7)
    cb.set_label("Points above expected per shot")
    total = 100 * (p["pts"].sum() - p["xpts"].sum()) / len(p)
    ax.set_title(f"{player}{' ' + season if season else ''}: {len(p):,} shots, "
                 f"{total:+.1f} PAE per 100", loc="left", fontweight="bold")
    plt.tight_layout()
    plt.show()


shot_chart(career_pae.index[0])                 # best career shooter vs. expected
shot_chart(latest.index[0], "2025-26")          # best this season
# shot_chart("Stephen Curry")                   # any player you want
