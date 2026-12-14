# %% Setup -------------------------------------------------------------------------
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize

pd.set_option("display.width", 200)
ZONE_MAP = {"Restricted Area": "Rim", "In The Paint (Non-RA)": "Paint (non-RA)",
            "Mid-Range": "Midrange", "Left Corner 3": "Corner 3",
            "Right Corner 3": "Corner 3", "Above the Break 3": "Above-break 3"}
ZONES = ["Rim", "Paint (non-RA)", "Midrange", "Corner 3", "Above-break 3"]

df = pd.read_parquet("shots/shots_with_xp.parquet",
                     columns=["SEASON", "GAME_ID", "TEAM_ID", "TEAM_NAME",
                              "SHOT_ZONE_BASIC", "ACTION_TYPE", "pts", "xpts"])
df = df[df["SHOT_ZONE_BASIC"].isin(ZONE_MAP)].copy()
df["zone"] = df["SHOT_ZONE_BASIC"].map(ZONE_MAP)
LATEST = df["SEASON"].max()
cur = df[df["SEASON"] == LATEST]
fga_per_game = len(cur) / cur.groupby("TEAM_ID")["GAME_ID"].nunique().sum()

# %% Part 1 - the shot menu ---------------------------------------------------------
menu = cur.groupby("zone").agg(share=("pts", "size"), pps=("pts", "mean"))
menu["share"] /= menu["share"].sum()
print(f"{LATEST} shot menu by zone ({fga_per_game:.0f} FGA per team-game):")
print(menu.loc[ZONES].assign(share=lambda m: (100 * m["share"]).round(1),
                             pps=lambda m: m["pps"].round(3)).to_string())

by_type = cur.groupby(["zone", "ACTION_TYPE"]).agg(shots=("pts", "size"), pps=("pts", "mean"))
by_type = by_type[by_type["shots"] >= 1000].sort_values("pps", ascending=False)
print(f"\nBest and worst shot types (min 1,000 attempts in {LATEST}):")
print(by_type.head(8).round(3).to_string())
print("...")
print(by_type.tail(8).round(3).to_string())

# %% Part 2 - diminishing returns ---------------------------------------------------
ts = df.groupby(["SEASON", "TEAM_ID", "zone"]).agg(n=("pts", "size"), pps=("pts", "mean")).reset_index()
ts["share"] = ts["n"] / ts.groupby(["SEASON", "TEAM_ID"])["n"].transform("sum")

# Two-way demeaning removes (a) league-wide trends by season and (b) each franchise's
# usual level, so the slope comes from a team shifting its own mix year to year.
def demean(x, g1, g2):
    x = x - x.groupby(g1).transform("mean")
    return x - x.groupby(g2).transform("mean")


slopes = {}
fig, axes = plt.subplots(1, 5, figsize=(16, 3.6), sharey=True)
for ax, z in zip(axes, ZONES):
    d = ts[ts["zone"] == z].copy()
    xs = demean(d["share"], d["SEASON"], d["TEAM_ID"])
    ys = demean(d["pps"], d["SEASON"], d["TEAM_ID"])
    b = np.polyfit(xs, ys, 1)[0]
    resid = ys - b * xs
    se = np.sqrt((resid ** 2).sum() / (len(xs) - 2) / ((xs - xs.mean()) ** 2).sum())
    slopes[z] = (b, se)
    ax.scatter(100 * xs, ys, s=8, alpha=0.3, color="#2a78d6", edgecolor="none")
    grid = np.linspace(xs.min(), xs.max(), 20)
    ax.plot(100 * grid, b * grid, color="#eb6834", linewidth=2)
    ax.set_title(z, loc="left", fontsize=11, fontweight="bold")
    ax.set_xlabel("Share vs. team norm (pct pts)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color="#eeeeee")
axes[0].set_ylabel("PPS vs. team norm")
fig.suptitle("Does a zone get less efficient when a team takes more of it?",
             x=0.01, ha="left", fontweight="bold")
plt.tight_layout()
plt.show()

print("\nDiminishing returns: change in PPS when a zone's share rises 10 percentage points")
for z, (b, se) in slopes.items():
    print(f"  {z:<15} {b / 10:+.3f} PPS  (95% CI {(b - 1.96 * se) / 10:+.3f} to "
          f"{(b + 1.96 * se) / 10:+.3f})")
# Caveat: teams don't change their mix at random (e.g. they add 3s when they sign
# shooters), so this slope is an association, not a clean causal effect.

# %% Part 3 - optimizer -------------------------------------------------------------
# Keep every zone inside the range real teams used in the last 3 seasons, so the
# optimizer never recommends a mix nobody has tried.
recent = ts[ts["SEASON"].isin(sorted(ts["SEASON"].unique())[-3:])]
bounds = [(recent.loc[recent["zone"] == z, "share"].min(),
           recent.loc[recent["zone"] == z, "share"].max()) for z in ZONES]


def optimize(shares_now, pps_now):
    b = np.array([min(slopes[z][0], 0.0) for z in ZONES])   # no "increasing returns"
    c = pps_now - b * shares_now                             # line through today's point

    def neg_pps(s):
        return -(s * (c + b * s)).sum()

    out = minimize(neg_pps, shares_now, method="SLSQP", bounds=bounds,
                   constraints=[{"type": "eq", "fun": lambda s: s.sum() - 1}])
    s = out.x
    return s, c + b * s, -neg_pps(s)


def report(label, shares_now, pps_now):
    s_opt, pps_opt, total_opt = optimize(shares_now, pps_now)
    total_now = (shares_now * pps_now).sum()
    table = pd.DataFrame({
        "share now %": 100 * shares_now, "optimal %": 100 * s_opt,
        "shots/game now": fga_per_game * shares_now, "shots/game optimal": fga_per_game * s_opt,
        "PPS now": pps_now, "PPS at optimal": pps_opt}, index=ZONES)
    print(f"\n=== {label} ===")
    print(table.round(2).to_string())
    print(f"Points per shot: {total_now:.3f} -> {total_opt:.3f}  "
          f"(+{fga_per_game * (total_opt - total_now):.1f} points per game on FGs)")

    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = np.arange(len(ZONES))
    ax.bar(x - 0.2, 100 * shares_now, width=0.38, color="#2a78d6", label="Current mix")
    ax.bar(x + 0.2, 100 * s_opt, width=0.38, color="#eb6834", label="Optimal mix")
    for i in range(len(ZONES)):
        ax.text(x[i] - 0.2, 100 * shares_now[i] + 0.5, f"{100 * shares_now[i]:.0f}%",
                ha="center", fontsize=8, color="#333333")
        ax.text(x[i] + 0.2, 100 * s_opt[i] + 0.5, f"{100 * s_opt[i]:.0f}%",
                ha="center", fontsize=8, color="#333333")
    ax.set_xticks(x, ZONES)
    ax.set_ylabel("% of field goal attempts")
    ax.set_title(f"{label}: current vs. optimal shot mix", loc="left", fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e5e5e5")
    ax.set_axisbelow(True)
    ax.legend(frameon=False)
    plt.tight_layout()
    plt.show()
    return table


league = report(f"League, {LATEST}", menu.loc[ZONES, "share"].values, menu.loc[ZONES, "pps"].values)


# %% Part 4 - any single team ------------------------------------------------------
def team_mix(team_name, season=LATEST):
    names = df.groupby(["SEASON", "TEAM_ID"])["TEAM_NAME"].first().reset_index()
    d = ts.merge(names, on=["SEASON", "TEAM_ID"])
    d = d[(d["TEAM_NAME"] == team_name) & (d["SEASON"] == season)].set_index("zone").loc[ZONES]
    return report(f"{team_name}, {season}", d["share"].values, d["pps"].values)


print("\nTeams:", sorted(cur["TEAM_NAME"].unique()))
team_mix(sorted(cur["TEAM_NAME"].unique())[0])      # replace with any team name above

# %% Part 5 - which team's shot mix is closest to the optimal? ----------------------
# Distance = total percentage points a team is off from the optimal mix, summed over
# the five zones (|actual% - optimal%|). 0 means a perfect match; half of it is the
# share of shots a team would have to move to hit the optimum exactly.
import os

opt = league["optimal %"]                                    # optimal % per zone (from Part 3)
names = df.groupby(["SEASON", "TEAM_ID"])["TEAM_NAME"].first()
mix = (ts.pivot_table(index=["SEASON", "TEAM_ID"], columns="zone", values="share")[ZONES] * 100)
mix = mix.fillna(0)

dist = mix.sub(opt, axis=1)                                  # + = takes more than optimal
closeness = pd.DataFrame({"team": names.reindex(mix.index).values,
                          "pct pts off": dist.abs().sum(axis=1).values}, index=mix.index)
closeness = closeness.join(mix.round(1))

# Add records if predict_records.py has been run (it saves shots/team_seasons.parquet)
if os.path.exists("shots/team_seasons.parquet"):
    rec = pd.read_parquet("shots/team_seasons.parquet").set_index(["SEASON", "TEAM_ID"])
    closeness = closeness.join(rec[["W", "L", "win_pct"]])

show_cols = ["team", "pct pts off"] + ZONES + [c for c in ["W", "L"] if c in closeness]
latest_close = closeness.xs(LATEST, level="SEASON").sort_values("pct pts off")
print(f"\nOptimal mix (%): " + ", ".join(f"{z} {opt[z]:.1f}" for z in ZONES))
print(f"\nClosest to the optimal mix in {LATEST}:")
print(latest_close[show_cols].head(10).round(1).to_string(index=False))
top5 = latest_close.head(5).copy()
top5.insert(0, "rank", range(1, 6))
print(f"\nTop 5 closest teams to the optimal mix, {LATEST}:")
for _, r in top5.iterrows():
    diffs = ", ".join(f"{z} {r[z] - opt[z]:+.1f}" for z in ZONES)
    record = f" ({int(r['W'])}-{int(r['L'])})" if "W" in r and pd.notna(r["W"]) else ""
    print(f"  {r['rank']}. {r['team']}{record}: {r['pct pts off']:.1f} pct pts off  [{diffs}]")

# Chart: the top 5 next to the optimal mix, zone by zone
fig, ax = plt.subplots(figsize=(11, 4.8))
x = np.arange(len(ZONES))
series = [("Optimal mix", opt.values, "#333333")] + [
    (f"{i + 1}. {r['team']}", r[ZONES].values.astype(float), c)
    for i, ((_, r), c) in enumerate(zip(top5.iterrows(),
                                        ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]))]
w = 0.8 / len(series)
for j, (label, vals, color) in enumerate(series):
    ax.bar(x + (j - (len(series) - 1) / 2) * w, vals, width=w * 0.9, color=color, label=label)
ax.set_xticks(x, ZONES)
ax.set_ylabel("% of field goal attempts")
ax.set_title(f"Top 5 teams closest to the optimal shot mix, {LATEST}", loc="left", fontweight="bold")
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="y", color="#e5e5e5")
ax.set_axisbelow(True)
ax.legend(frameon=False, ncol=3, fontsize=9)
plt.tight_layout()
plt.show()

print(f"\nFarthest from it in {LATEST}:")
print(latest_close[show_cols].tail(5).round(1).to_string(index=False))

all_time = closeness.sort_values("pct pts off").reset_index()
print(f"\nClosest team-seasons since {df['SEASON'].min()}:")
print(all_time[["SEASON"] + show_cols].head(10).round(1).to_string(index=False))

best = latest_close.index[0]
best_name = latest_close.iloc[0]["team"]
print(f"\n{best_name} ({LATEST}) vs. the optimal mix, percentage points by zone "
      f"(+ = takes more than optimal):")
print(dist.loc[(LATEST, best)].round(1).to_string())

# Chart: optimal vs. the closest team vs. the league
fig, ax = plt.subplots(figsize=(9, 4.5))
x = np.arange(len(ZONES))
bars = [("Optimal mix", opt.values, "#eb6834"),
        (f"{best_name} (closest)", mix.loc[(LATEST, best)].values, "#2a78d6"),
        (f"League average", 100 * menu.loc[ZONES, "share"].values, "#b9b9b9")]
for j, (label, vals, color) in enumerate(bars):
    pos = x + (j - 1) * 0.27
    ax.bar(pos, vals, width=0.25, color=color, label=label)
    for p, v in zip(pos, vals):
        ax.text(p, v + 0.5, f"{v:.0f}%", ha="center", fontsize=8, color="#333333")
ax.set_xticks(x, ZONES)
ax.set_ylabel("% of field goal attempts")
ax.set_title(f"Closest team to the optimal shot mix, {LATEST}", loc="left", fontweight="bold")
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="y", color="#e5e5e5")
ax.set_axisbelow(True)
ax.legend(frameon=False)
plt.tight_layout()
plt.show()

# Do teams closer to the optimal mix win more? (needs records)
if "win_pct" in closeness:
    c = closeness.dropna(subset=["win_pct"])
    # compare within season, since the optimum is based on today's league
    recent_c = c[c.index.get_level_values("SEASON").isin(sorted(ts["SEASON"].unique())[-3:])]
    r = np.corrcoef(recent_c["pct pts off"], recent_c["win_pct"])[0, 1]
    print(f"\nLast 3 seasons: correlation between distance from optimal and win% = {r:+.2f}"
          f"  (negative = closer teams win more)")
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(recent_c["pct pts off"], 100 * recent_c["win_pct"], s=30, color="#2a78d6",
               edgecolor="white", linewidth=1)
    b = np.polyfit(recent_c["pct pts off"], 100 * recent_c["win_pct"], 1)
    xs_line = np.linspace(recent_c["pct pts off"].min(), recent_c["pct pts off"].max(), 20)
    ax.plot(xs_line, np.polyval(b, xs_line), color="#eb6834", linewidth=2,
            label=f"r = {r:+.2f}")
    ax.set(xlabel="Distance from optimal mix (total pct pts off)", ylabel="Win %")
    ax.set_title("Do teams closer to the optimal mix win more?", loc="left", fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color="#e5e5e5")
    ax.legend(frameon=False)
    plt.tight_layout()
    plt.show()
