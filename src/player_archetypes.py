"""
Player shooting archetypes: cluster player-seasons by WHERE they shoot from.
Run in Colab after load_nba_shots.py (reads shots/all_shots.parquet).

  Part 1  Features: each player-season's share of shots from each location
  Part 2  K-means clusters, automatically named by their shot profile
  Part 3  Profile chart: what each archetype's shot diet looks like
  Part 4  PCA map with axes described in plain words
  Part 5  How the archetypes' share of the league changed over time
  Part 6  Example players for each archetype

Rename clusters any time by filling in CUSTOM_NAMES after looking at Part 3.
"""

# %% Part 1 - features ------------------------------------------------------------
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

pd.set_option("display.width", 200)
K = 5                     # number of archetypes
MIN_FGA = 300             # player-seasons with fewer shots are too noisy
CUSTOM_NAMES = {}         # e.g. {0: "Rim runners", 3: "Floor spacers"} - overrides auto names
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#7a5cc7"]

ZONE_MAP = {"Restricted Area": "Rim", "In The Paint (Non-RA)": "Paint",
            "Mid-Range": "Midrange", "Left Corner 3": "Corner 3",
            "Right Corner 3": "Corner 3", "Above the Break 3": "Above-break 3"}
ZONES = ["Rim", "Paint", "Midrange", "Corner 3", "Above-break 3"]

df = pd.read_parquet("shots/all_shots.parquet",
                     columns=["SEASON", "PLAYER_ID", "PLAYER_NAME", "SHOT_ZONE_BASIC"])
df = df[df["SHOT_ZONE_BASIC"].isin(ZONE_MAP)]
df["zone"] = df["SHOT_ZONE_BASIC"].map(ZONE_MAP)

ps = pd.crosstab([df["SEASON"], df["PLAYER_ID"]], df["zone"])[ZONES]
fga = ps.sum(axis=1)
ps = ps[fga >= MIN_FGA]
shares = ps.div(ps.sum(axis=1), axis=0)                     # each row sums to 1
shares.columns = [f"% {z}" for z in ZONES]
names = df.groupby(["SEASON", "PLAYER_ID"])["PLAYER_NAME"].first()
print(f"{len(shares):,} player-seasons with at least {MIN_FGA} FGA")

# %% Part 2 - cluster and name ------------------------------------------------------
Z = StandardScaler().fit_transform(shares)
km = KMeans(n_clusters=K, n_init=20, random_state=0).fit(Z)
shares["cluster"] = km.labels_

profile = shares.groupby("cluster").mean() * 100          # average % of shots per location
league_avg = shares.drop(columns="cluster").mean() * 100


def auto_name(row):
    """Name a cluster after the locations it uses most MORE than the league average."""
    over = (row - league_avg).sort_values(ascending=False)
    top = [c.replace("% ", "") for c in over.index[:2] if over[c] > 2]
    if not top:
        return "Balanced"
    return " + ".join(top) + " heavy"


cluster_name = {c: CUSTOM_NAMES.get(c, auto_name(profile.loc[c])) for c in profile.index}
# Make duplicate names unique by adding the cluster's top location share
seen = {}
for c, n in cluster_name.items():
    seen.setdefault(n, []).append(c)
for n, cs in seen.items():
    if len(cs) > 1:
        for c in cs:
            top = profile.loc[c].idxmax().replace("% ", "")
            cluster_name[c] = f"{n} ({profile.loc[c].max():.0f}% {top})"

shares["archetype"] = shares["cluster"].map(cluster_name)
ORDER = profile.sort_values("% Rim", ascending=False).index.map(cluster_name).tolist()  # inside -> out
COLOR = dict(zip(ORDER, COLORS))

table = profile.rename(index=cluster_name).loc[ORDER].round(1)
table.index.name = "archetype"
table["player-seasons"] = shares["archetype"].value_counts().reindex(ORDER)
print("\nAverage % of each archetype's shots by location:")
print(table.to_string())

# %% Part 3 - what each archetype's shot diet looks like ------------------------------
ZONE_COLORS = dict(zip(ZONES, ["#1f4e8c", "#5b8fd4", "#b9b9b9", "#f2a65a", "#d9622b"]))
fig, ax = plt.subplots(figsize=(10, 0.8 * K + 1.5))
left = np.zeros(K)
for z in ZONES:
    vals = table[f"% {z}"].values
    ax.barh(ORDER, vals, left=left, color=ZONE_COLORS[z], edgecolor="white", linewidth=2,
            height=0.6, label=z)
    for i, v in enumerate(vals):
        if v >= 6:   # label segments big enough to fit text
            ax.text(left[i] + v / 2, i, f"{v:.0f}%", ha="center", va="center", fontsize=9,
                    color="white" if z in ("Rim", "Above-break 3") else "#222222")
    left += vals
ax.invert_yaxis()
ax.set_xlim(0, 100)
ax.set_xlabel("% of the archetype's field goal attempts")
ax.set_title("Where each archetype shoots from", loc="left", fontweight="bold")
ax.legend(ncol=5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.18))
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.show()

# %% Part 4 - PCA map with readable axes ----------------------------------------------
pca = PCA(n_components=2).fit(Z)
pcs = pca.transform(Z)
features = [c.replace("% ", "") for c in shares.columns[:len(ZONES)]]


def axis_label(i):
    """Describe a principal component by the locations at each end."""
    load = pd.Series(pca.components_[i], index=features).sort_values()
    neg = " & ".join(load.index[:2])
    pos = " & ".join(load.index[::-1][:2])
    return (f"PC{i + 1} ({100 * pca.explained_variance_ratio_[i]:.0f}% of variation)\n"
            f"← more {neg}        more {pos} →")


fig, ax = plt.subplots(figsize=(10, 7))
for name in ORDER:
    m = (shares["archetype"] == name).values
    ax.scatter(pcs[m, 0], pcs[m, 1], s=8, alpha=0.4, color=COLOR[name], edgecolor="none",
               label=name)
for name in ORDER:                                           # label each cluster's center
    m = (shares["archetype"] == name).values
    cx, cy = pcs[m, 0].mean(), pcs[m, 1].mean()
    ax.annotate(name, (cx, cy), ha="center", va="center", fontsize=10, fontweight="bold",
                color="#111111", bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=COLOR[name], lw=1.5))
ax.set_xlabel(axis_label(0))
ax.set_ylabel(axis_label(1))
ax.set_title("Player-season shooting archetypes", loc="left", fontweight="bold")
ax.legend(frameon=False, markerscale=3, loc="upper left", bbox_to_anchor=(1.01, 1))
ax.spines[["top", "right"]].set_visible(False)
ax.grid(color="#eeeeee")
plt.tight_layout()
plt.show()

# %% Part 5 - archetypes over time ------------------------------------------------------
share_by_season = (pd.crosstab(shares.index.get_level_values("SEASON"), shares["archetype"],
                               normalize="index") * 100)[ORDER]
years = share_by_season.index.str[:4].astype(int)

fig, ax = plt.subplots(figsize=(12, 6))
for name in ORDER:
    ax.plot(years, share_by_season[name], color=COLOR[name], linewidth=2.2, label=name)
# Label each line at its right end, nudged apart so labels don't overlap
last = share_by_season.iloc[-1].sort_values()
lo, hi = ax.get_ylim()
gap, placed = (hi - lo) * 0.05, []
for name, v in last.items():
    y = v if not placed else max(v, placed[-1] + gap)
    placed.append(y)
    ax.annotate(f"{name} {v:.0f}%", xy=(years[-1], v), xytext=(years[-1] + 0.4, y),
                va="center", fontsize=9, color=COLOR[name], fontweight="bold")
ax.set_xlim(years[0], years[-1] + 6)
ax.set_xticks(years[::3], share_by_season.index[::3])
ax.set_xlabel("Season")
ax.set_ylabel("% of qualified player-seasons")
ax.set_title("How the league's mix of shooting archetypes changed", loc="left", fontweight="bold")
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.12), ncol=K)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="y", color="#e5e5e5")
plt.tight_layout()
plt.show()

# %% Part 6 - example players -------------------------------------------------------------
latest = shares.index.get_level_values("SEASON").max()
cur = shares.xs(latest, level="SEASON").copy()
cur["player"] = names.xs(latest).reindex(cur.index)
cur["fga"] = fga.xs(latest).reindex(cur.index)
print(f"\nExample players, {latest} (most shots in each archetype):")
for name in ORDER:
    top = cur[cur["archetype"] == name].nlargest(6, "fga")["player"].tolist()
    print(f"  {name:<32} {', '.join(top)}")
