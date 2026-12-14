"""
Optimal mix of threes vs. twos.
Run in Colab after load_nba_shots.py (reads shots/all_shots.parquet).

  Part 1  League trend: 3-point attempt rate and points per shot (PPS) of 2s vs 3s
  Part 2  Diminishing returns: how PPS of 2s and 3s changes as a team shoots more 3s
  Part 3  The optimal 3-point share (closed form) and what it means per game
  Part 4  Any team: its current mix vs. its optimum
  Part 5  Variance: does an underdog gain by shooting more 3s? (simulation)

Model. Let s = share of field goal attempts that are threes. Each shot type's PPS
changes linearly with s:
    PPS_3(s) = c3 + b3*s,     PPS_2(s) = c2 + b2*s
Points per shot:  f(s) = s*PPS_3(s) + (1 - s)*PPS_2(s)
Setting f'(s) = 0:  s* = (c2 - c3 - b2) / (2*(b3 - b2))       (a maximum when b3 < b2)
"""

# %% Setup and Part 1 - league trend -------------------------------------------------
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

pd.set_option("display.width", 200)
BLUE, ORANGE, AQUA, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#888888"

df = pd.read_parquet("shots/all_shots.parquet",
                     columns=["SEASON", "GAME_ID", "TEAM_ID", "TEAM_NAME", "SHOT_ZONE_BASIC",
                              "SHOT_TYPE", "SHOT_MADE_FLAG"])
df = df[df["SHOT_ZONE_BASIC"] != "Backcourt"]                 # drop end-of-quarter heaves
df["three"] = df["SHOT_TYPE"].str.startswith("3").astype(int)
df["pts"] = df["SHOT_MADE_FLAG"] * np.where(df["three"] == 1, 3, 2)
LATEST = df["SEASON"].max()

league = df.groupby("SEASON").apply(lambda d: pd.Series({
    "3PA share %": 100 * d["three"].mean(),
    "PPS on 2s": d.loc[d["three"] == 0, "pts"].mean(),
    "PPS on 3s": d.loc[d["three"] == 1, "pts"].mean()}))
print("League by season:")
print(league.round(3).to_string())

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5))
x = league.index.str[:4].astype(int)
ax1.plot(x, league["3PA share %"], color=BLUE, linewidth=2)
ax1.set_title("Share of shots that are 3-pointers", loc="left", fontweight="bold")
ax1.set_ylabel("% of field goal attempts")
ax2.plot(x, league["PPS on 3s"], color=BLUE, linewidth=2, label="3-pointers")
ax2.plot(x, league["PPS on 2s"], color=ORANGE, linewidth=2, label="2-pointers")
ax2.set_title("Points per shot: 2s vs. 3s", loc="left", fontweight="bold")
ax2.set_ylabel("Points per attempt")
ax2.legend(frameon=False)
for ax in (ax1, ax2):
    ax.set_xlabel("Season (start year)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e5e5e5")
plt.tight_layout()
plt.show()

# %% Part 2 - diminishing returns ----------------------------------------------------
ts = df.groupby(["SEASON", "TEAM_ID"]).apply(lambda d: pd.Series({
    "s": d["three"].mean(),
    "pps3": d.loc[d["three"] == 1, "pts"].mean(),
    "pps2": d.loc[d["three"] == 0, "pts"].mean(),
    "fga_pg": len(d) / d["GAME_ID"].nunique()})).reset_index()


def demean(col):
    """Remove each season's league average and each franchise's usual level."""
    v = ts[col] - ts.groupby("SEASON")[col].transform("mean")
    return v - v.groupby(ts["TEAM_ID"]).transform("mean")


xs = demean("s")
slopes = {}
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharex=True)
for ax, col, label, color in [(axes[0], "pps3", "3-pointers", BLUE), (axes[1], "pps2", "2-pointers", ORANGE)]:
    ys = demean(col)
    b = np.polyfit(xs, ys, 1)[0]
    se = np.sqrt(((ys - b * xs) ** 2).sum() / (len(xs) - 2) / ((xs - xs.mean()) ** 2).sum())
    slopes[col] = (b, se)
    ax.scatter(100 * xs, ys, s=10, alpha=0.35, color=color, edgecolor="none")
    grid = np.linspace(xs.min(), xs.max(), 20)
    ax.plot(100 * grid, b * grid, color="#333333", linewidth=2)
    ax.set_title(f"PPS on {label} vs. 3PA share", loc="left", fontweight="bold")
    ax.set_xlabel("3PA share vs. team norm (pct pts)")
    ax.set_ylabel("PPS vs. team norm")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color="#eeeeee")
plt.tight_layout()
plt.show()

b3, se3 = slopes["pps3"]
b2, se2 = slopes["pps2"]
print("\nWhen a team raises its 3PA share by 10 percentage points:")
print(f"  PPS on 3s changes {b3 / 10:+.3f}  (95% CI {(b3 - 1.96 * se3) / 10:+.3f} to {(b3 + 1.96 * se3) / 10:+.3f})")
print(f"  PPS on 2s changes {b2 / 10:+.3f}  (95% CI {(b2 - 1.96 * se2) / 10:+.3f} to {(b2 + 1.96 * se2) / 10:+.3f})")
# Expect b3 < 0 (extra 3s are worse 3s). b2 may be > 0: the 2s a team gives up
# first are long midrange shots, so the 2s that remain are better ones.
# Caveat: teams don't change their mix at random, so these are associations.

# %% Part 3 - the optimum -------------------------------------------------------------
recent = ts[ts["SEASON"].isin(sorted(ts["SEASON"].unique())[-3:])]
S_MIN, S_MAX = recent["s"].min(), recent["s"].max()          # range real teams used lately


def optimum(s_now, pps3_now, pps2_now):
    """Lines through the team's current point with the estimated slopes, then maximize f(s)."""
    c3, c2 = pps3_now - b3 * s_now, pps2_now - b2 * s_now
    f = lambda s: s * (c3 + b3 * s) + (1 - s) * (c2 + b2 * s)
    if b3 - b2 < 0:                                            # concave: interior maximum
        s_star = (c2 - c3 - b2) / (2 * (b3 - b2))
    else:                                                      # no diminishing returns
        s_star = S_MAX if f(S_MAX) > f(S_MIN) else S_MIN
    s_clip = float(np.clip(s_star, S_MIN, S_MAX))
    return s_star, s_clip, f


cur = df[df["SEASON"] == LATEST]
s0 = cur["three"].mean()
p3, p2 = cur.loc[cur["three"] == 1, "pts"].mean(), cur.loc[cur["three"] == 0, "pts"].mean()
fga = recent.loc[recent["SEASON"] == LATEST, "fga_pg"].mean()
s_star, s_opt, f = optimum(s0, p3, p2)

print(f"\n=== League, {LATEST} ({fga:.0f} FGA per team-game) ===")
print(f"Current:  {100 * s0:.1f}% threes -> {fga * s0:.1f} 3PA and {fga * (1 - s0):.1f} 2PA per game, "
      f"{f(s0):.3f} points per shot")
print(f"Optimal:  {100 * s_opt:.1f}% threes -> {fga * s_opt:.1f} 3PA and {fga * (1 - s_opt):.1f} 2PA per game, "
      f"{f(s_opt):.3f} points per shot")
if s_opt != s_star:
    print(f"  (the unconstrained optimum is {100 * s_star:.1f}%, outside the "
          f"{100 * S_MIN:.0f}-{100 * S_MAX:.0f}% range teams have used, so it is capped)")
print(f"Gain: {fga * (f(s_opt) - f(s0)):+.1f} points per game from field goals")


def plot_curve(f, s_now, s_opt, title):
    grid = np.linspace(S_MIN, S_MAX, 200)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(100 * grid, fga * f(grid), color=BLUE, linewidth=2)
    ax.scatter([100 * s_now], [fga * f(s_now)], s=60, color=GRAY, zorder=3, label=f"Current ({100 * s_now:.0f}%)")
    ax.scatter([100 * s_opt], [fga * f(s_opt)], s=60, color=ORANGE, zorder=3, label=f"Optimal ({100 * s_opt:.0f}%)")
    ax.set(xlabel="Share of shots that are 3-pointers (%)",
           ylabel=f"Field goal points per game ({fga:.0f} FGA)")
    ax.set_title(title, loc="left", fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color="#e5e5e5")
    ax.legend(frameon=False)
    plt.tight_layout()
    plt.show()


plot_curve(f, s0, s_opt, f"Expected points vs. 3-point share, league {LATEST}")


# %% Part 4 - any team ----------------------------------------------------------------
names = df.groupby(["SEASON", "TEAM_ID"])["TEAM_NAME"].first()
ts["team"] = pd.MultiIndex.from_frame(ts[["SEASON", "TEAM_ID"]]).map(names)


def team_threes(team_name, season=LATEST):
    r = ts[(ts["team"] == team_name) & (ts["SEASON"] == season)]
    if r.empty:
        print("Team not found. Options:", sorted(ts.loc[ts["SEASON"] == season, "team"]))
        return
    r = r.iloc[0]
    s_star, s_opt, f = optimum(r["s"], r["pps3"], r["pps2"])
    print(f"\n{team_name} {season}: shoots {100 * r['s']:.1f}% threes "
          f"(PPS {r['pps3']:.3f} on 3s, {r['pps2']:.3f} on 2s)")
    print(f"  optimal {100 * s_opt:.1f}% -> {r['fga_pg'] * s_opt:.1f} 3PA, "
          f"{r['fga_pg'] * (1 - s_opt):.1f} 2PA per game; "
          f"gain {r['fga_pg'] * (f(s_opt) - f(r['s'])):+.1f} points per game")
    plot_curve(f, r["s"], s_opt, f"{team_name} {season}: expected points vs. 3-point share")


print("\nTeams:", sorted(ts.loc[ts["SEASON"] == LATEST, "team"]))
team_threes(sorted(ts.loc[ts["SEASON"] == LATEST, "team"])[0])    # try any team name above

# %% Part 5 - variance: should underdogs shoot more threes? ----------------------------
# Threes add variance. If you're the weaker team, variance helps: you need a lucky night.
# Simulate games: our team shoots FGA shots with 3PA share s; the opponent uses the league
# mix with a given edge in points per shot. Free throws and turnovers are ignored.
rng = np.random.default_rng(0)
c3, c2 = p3 - b3 * s0, p2 - b2 * s0


def win_prob(s, edge, n_sims=40_000):
    n = int(round(fga))
    n3 = int(round(s * n))
    pct3 = (c3 + b3 * s) / 3                       # make rates implied by PPS
    pct2 = (c2 + b2 * s) / 2
    ours = 3 * rng.binomial(n3, pct3, n_sims) + 2 * rng.binomial(n - n3, pct2, n_sims)
    opp_n3 = int(round(s0 * n))
    o3 = min((p3 + edge) / 3, 0.99)
    o2 = min((p2 + edge) / 2, 0.99)
    theirs = 3 * rng.binomial(opp_n3, o3, n_sims) + 2 * rng.binomial(n - opp_n3, o2, n_sims)
    return (ours > theirs).mean() + 0.5 * (ours == theirs).mean()


grid = np.linspace(S_MIN, S_MAX, 15)
fig, ax = plt.subplots(figsize=(8, 4.5))
print("\nWin probability by 3PA share (opponent's edge in points per shot):")
for edge, label, color in [(-0.05, "We're better (opp -0.05 PPS)", AQUA),
                           (0.0, "Even matchup", BLUE),
                           (0.08, "We're the underdog (opp +0.08 PPS)", ORANGE)]:
    wp = np.array([win_prob(s, edge) for s in grid])
    ax.plot(100 * grid, 100 * wp, color=color, linewidth=2, label=label)
    best = grid[wp.argmax()]
    print(f"  {label:<36} best 3PA share {100 * best:.0f}%  (win prob {100 * wp.max():.0f}%)")
ax.set(xlabel="Share of shots that are 3-pointers (%)", ylabel="Win probability (%)")
ax.set_title("Win probability vs. 3-point share", loc="left", fontweight="bold")
ax.spines[["top", "right"]].set_visible(False)
ax.grid(color="#e5e5e5")
ax.legend(frameon=False)
plt.tight_layout()
plt.show()
