"""
Optimal shot mix for THIS season (2026-27) and the 5 teams closest to it.
Run in Colab after merge_current_season.py and xpts_analysis.py
(reads shots/shots_with_xp.parquet and shots/scores_2026-27.parquet).

Why it's noisy: only ~17 games per team so far. So:
  - the diminishing-returns slopes come from all 20+ seasons (stable), while
    this season sets the current shares and points per shot (PPS);
  - a bootstrap (resampling this season's games) shows how much the optimum and
    the top-5 ranking could move just from small-sample luck.

  Part 1  This season's shot menu
  Part 2  Diminishing-returns slopes from all seasons
  Part 3  Optimal mix for this season, with a bootstrap range
  Part 4  Top 5 teams closest to it, and how often each stays in the top 5
"""

# %% Setup and Part 1 ----------------------------------------------------------------
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize

pd.set_option("display.width", 200)
SEASON = "2026-27"
B = 300                     # bootstrap resamples
rng = np.random.default_rng(0)
ZONE_MAP = {"Restricted Area": "Rim", "In The Paint (Non-RA)": "Paint (non-RA)",
            "Mid-Range": "Midrange", "Left Corner 3": "Corner 3",
            "Right Corner 3": "Corner 3", "Above the Break 3": "Above-break 3"}
ZONES = ["Rim", "Paint (non-RA)", "Midrange", "Corner 3", "Above-break 3"]
TEAM_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]

df = pd.read_parquet("shots/shots_with_xp.parquet",
                     columns=["SEASON", "GAME_ID", "TEAM_ID", "TEAM_NAME", "HTM", "VTM",
                              "SHOT_ZONE_BASIC", "pts"])
df = df[df["SHOT_ZONE_BASIC"].isin(ZONE_MAP)].copy()
df["zone"] = df["SHOT_ZONE_BASIC"].map(ZONE_MAP)
cur = df[df["SEASON"] == SEASON]
n_games = cur["GAME_ID"].nunique()
fga_per_game = len(cur) / cur.groupby("TEAM_ID")["GAME_ID"].nunique().sum()

menu = cur.groupby("zone").agg(shots=("pts", "size"), pps=("pts", "mean")).loc[ZONES]
menu["share"] = menu["shots"] / menu["shots"].sum()
print(f"{SEASON} so far: {n_games} games, {len(cur):,} shots, {fga_per_game:.0f} FGA per team-game")
print(menu.assign(share=lambda m: (100 * m["share"]).round(1), pps=lambda m: m["pps"].round(3)).to_string())

# %% Part 2 - diminishing returns from all seasons ------------------------------------
ts = df.groupby(["SEASON", "TEAM_ID", "zone"]).agg(n=("pts", "size"), pps=("pts", "mean")).reset_index()
ts["share"] = ts["n"] / ts.groupby(["SEASON", "TEAM_ID"])["n"].transform("sum")
full = ts[ts["SEASON"] != SEASON]                   # finished seasons only, for the slopes


def demean(x, g1, g2):
    x = x - x.groupby(g1).transform("mean")
    return x - x.groupby(g2).transform("mean")


slopes = {}
for z in ZONES:
    d = full[full["zone"] == z]
    xs = demean(d["share"], d["SEASON"], d["TEAM_ID"])
    ys = demean(d["pps"], d["SEASON"], d["TEAM_ID"])
    slopes[z] = min(np.polyfit(xs, ys, 1)[0], 0.0)  # no "increasing returns"
print("\nPPS change per +10 pct pts of share (from all past seasons):",
      {z: round(b / 10, 3) for z, b in slopes.items()})

# %% Part 3 - optimal mix + bootstrap ---------------------------------------------------
recent = ts[ts["SEASON"].isin(sorted(ts["SEASON"].unique())[-3:])]
bounds = [(recent.loc[recent["zone"] == z, "share"].min(),
           recent.loc[recent["zone"] == z, "share"].max()) for z in ZONES]
b_vec = np.array([slopes[z] for z in ZONES])


def optimize(shares_now, pps_now):
    c = pps_now - b_vec * shares_now
    out = minimize(lambda s: -(s * (c + b_vec * s)).sum(), shares_now, method="SLSQP",
                   bounds=bounds, constraints=[{"type": "eq", "fun": lambda s: s.sum() - 1}])
    return out.x, (out.x * (c + b_vec * out.x)).sum()


s_opt, pps_opt = optimize(menu["share"].values, menu["pps"].values)
pps_now = (menu["share"] * menu["pps"]).sum()

# Per game x team x zone totals, so resampling games is just reweighting rows
gz = cur.groupby(["GAME_ID", "TEAM_ID", "zone"]).agg(n=("pts", "size"), p=("pts", "sum")).reset_index()
game_ids = np.sort(cur["GAME_ID"].unique())
gz["g"] = np.searchsorted(game_ids, gz["GAME_ID"])
gz["z"] = gz["zone"].map({z: i for i, z in enumerate(ZONES)})
teams = np.sort(cur["TEAM_ID"].unique())
gz["t"] = np.searchsorted(teams, gz["TEAM_ID"])
T, Z = len(teams), len(ZONES)


def team_mix(weights):
    """Each team's share of shots by zone (T x Z), for game weights."""
    w = weights[gz["g"].values] * gz["n"].values
    m = np.zeros((T, Z))
    np.add.at(m, (gz["t"].values, gz["z"].values), w)
    return m / m.sum(axis=1, keepdims=True)


boot_opt, boot_top5 = [], np.zeros(T)
for _ in range(B):
    wts = np.bincount(rng.integers(0, len(game_ids), len(game_ids)), minlength=len(game_ids))
    w = wts[gz["g"].values]
    n_z = np.bincount(gz["z"], weights=w * gz["n"], minlength=Z)
    p_z = np.bincount(gz["z"], weights=w * gz["p"], minlength=Z)
    s_b, _ = optimize(n_z / n_z.sum(), p_z / n_z)
    boot_opt.append(s_b)
    dist_b = np.abs(100 * team_mix(wts) - 100 * s_b).sum(axis=1)
    boot_top5[np.argsort(dist_b)[:5]] += 1
boot_opt = 100 * np.array(boot_opt)

opt_table = pd.DataFrame({
    "current %": 100 * menu["share"].values,
    "optimal %": 100 * s_opt,
    "90% range": [f"{lo:.1f} - {hi:.1f}" for lo, hi in
                  zip(np.percentile(boot_opt, 5, axis=0), np.percentile(boot_opt, 95, axis=0))],
    "shots/game optimal": fga_per_game * s_opt,
    "PPS now": menu["pps"].values}, index=ZONES)
print(f"\n=== Optimal shot mix, {SEASON} (90% range from {B} bootstrap resamples of games) ===")
print(opt_table.round({"current %": 1, "optimal %": 1, "shots/game optimal": 1, "PPS now": 3}).to_string())
print("(A zone with a zero-width range sits at the edge of what teams have actually tried;\n"
      " the optimizer wants to go further there in every resample.)")
print(f"Points per shot: {pps_now:.3f} -> {pps_opt:.3f}  "
      f"(+{fga_per_game * (pps_opt - pps_now):.1f} points per game on FGs)")

fig, ax = plt.subplots(figsize=(9, 4.5))
x = np.arange(Z)
lo, hi = np.percentile(boot_opt, 5, axis=0), np.percentile(boot_opt, 95, axis=0)
ax.bar(x - 0.2, 100 * menu["share"].values, width=0.38, color="#b9b9b9", label=f"League now ({SEASON})")
ax.bar(x + 0.2, 100 * s_opt, width=0.38, color="#eb6834", label="Optimal",
       yerr=[100 * s_opt - lo, hi - 100 * s_opt], error_kw=dict(ecolor="#555555", capsize=3, lw=1))
for i in range(Z):
    ax.text(x[i] - 0.2, 100 * menu["share"].values[i] + 0.6, f"{100 * menu['share'].values[i]:.0f}%",
            ha="center", fontsize=8, color="#333333")
    ax.text(x[i] + 0.2, hi[i] + 0.6, f"{100 * s_opt[i]:.0f}%", ha="center", fontsize=8, color="#333333")
ax.set_xticks(x, ZONES)
ax.set_ylabel("% of field goal attempts")
ax.set_title(f"Optimal shot mix, {SEASON} so far (bars = 90% bootstrap range)", loc="left", fontweight="bold")
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="y", color="#e5e5e5")
ax.set_axisbelow(True)
ax.legend(frameon=False)
plt.tight_layout()
plt.show()

# %% Part 4 - top 5 closest teams ---------------------------------------------------------
mix = 100 * team_mix(np.ones(len(game_ids)))
dist = np.abs(mix - 100 * s_opt).sum(axis=1)
names = cur.groupby("TEAM_ID")["TEAM_NAME"].first().reindex(teams).values

# Records from the downloaded scores (home team = the one whose abbreviation is HTM)
record = pd.Series("", index=teams)
score_file = f"shots/scores_{SEASON}.parquet"
if os.path.exists(score_file):
    sc = pd.read_parquet(score_file)
    gm = cur[["GAME_ID", "TEAM_ID", "HTM", "VTM"]].drop_duplicates(["GAME_ID", "TEAM_ID"])
    ab = pd.concat([gm[["TEAM_ID", "HTM"]].set_axis(["TEAM_ID", "a"], axis=1),
                    gm[["TEAM_ID", "VTM"]].set_axis(["TEAM_ID", "a"], axis=1)])
    own = ab.groupby("TEAM_ID")["a"].agg(lambda s: s.value_counts().index[0])
    gm["is_home"] = gm["TEAM_ID"].map(own) == gm["HTM"]
    gm = gm.merge(sc, on="GAME_ID")
    gm["won"] = np.where(gm["is_home"], gm["h"] > gm["a"], gm["a"] > gm["h"])
    wl = gm.groupby("TEAM_ID")["won"].agg(["sum", "size"])
    record = (wl["sum"].astype(int).astype(str) + "-" + (wl["size"] - wl["sum"]).astype(int).astype(str)).reindex(teams).fillna("")

res = pd.DataFrame({"team": names, "record": record.values, "pct pts off": dist,
                    "in top 5 (% of resamples)": 100 * boot_top5 / B}, index=teams)
res[ZONES] = mix
res = res.sort_values("pct pts off")
top5 = res.head(5)

print(f"\nTop 5 teams closest to the optimal mix, {SEASON}:")
for rank, (_, r) in enumerate(top5.iterrows(), 1):
    diffs = ", ".join(f"{z} {r[z] - 100 * s_opt[i]:+.1f}" for i, z in enumerate(ZONES))
    rec = f" ({r['record']})" if r["record"] else ""
    print(f"  {rank}. {r['team']}{rec}: {r['pct pts off']:.1f} pct pts off, "
          f"top 5 in {r['in top 5 (% of resamples)']:.0f}% of resamples  [{diffs}]")
print("\nAll teams:")
print(res[["team", "record", "pct pts off", "in top 5 (% of resamples)"] + ZONES].round(1).to_string(index=False))

fig, ax = plt.subplots(figsize=(11, 4.8))
series = [("Optimal", 100 * s_opt, "#333333")] + [
    (f"{i + 1}. {r['team']}", r[ZONES].values.astype(float), c)
    for i, ((_, r), c) in enumerate(zip(top5.iterrows(), TEAM_COLORS))]
w = 0.8 / len(series)
for j, (label, vals, color) in enumerate(series):
    ax.bar(x + (j - (len(series) - 1) / 2) * w, vals, width=w * 0.9, color=color, label=label)
ax.set_xticks(x, ZONES)
ax.set_ylabel("% of field goal attempts")
ax.set_title(f"Top 5 teams closest to the optimal shot mix, {SEASON}", loc="left", fontweight="bold")
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="y", color="#e5e5e5")
ax.set_axisbelow(True)
ax.legend(frameon=False, ncol=3, fontsize=9)
plt.tight_layout()
plt.show()
