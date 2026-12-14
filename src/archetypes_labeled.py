import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

ZONE_MAP = {"Restricted Area": "Rim", "In The Paint (Non-RA)": "Paint (non-RA)",
            "Mid-Range": "Midrange", "Left Corner 3": "Corner 3",
            "Right Corner 3": "Corner 3", "Above the Break 3": "Above-break 3"}
ZONES = ["Rim", "Paint (non-RA)", "Midrange", "Corner 3", "Above-break 3"]
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#7a5cc7", "#8a6d3b", "#555555"]
ZONE_COLORS = dict(zip(ZONES, ["#1f4e8c", "#5b8fd4", "#b9b9b9", "#f2a65a", "#d9622b"]))
CUSTOM_NAMES = {}   # optional: e.g. {0: "Rim runners", 3: "Floor spacers"} after checking the table

s = pd.read_parquet("shots/all_shots.parquet",
                    columns=["SEASON", "PLAYER_ID", "PLAYER_NAME", "SHOT_ZONE_BASIC"])
s = s[s["SHOT_ZONE_BASIC"].isin(ZONE_MAP)]
s["zone"] = s["SHOT_ZONE_BASIC"].map(ZONE_MAP)

# Shot profile: each player-season's share of attempts by zone (min 300 FGA)
counts = pd.crosstab([s["SEASON"], s["PLAYER_ID"], s["PLAYER_NAME"]], s["zone"])[ZONES]
counts = counts[counts.sum(axis=1) >= 300]
prof = counts.div(counts.sum(axis=1), axis=0)
X = StandardScaler().fit_transform(prof)
print(f"{len(prof):,} player-seasons")

# Choose k by silhouette score
for k in range(2, 9):
    lab = KMeans(k, n_init=10, random_state=0).fit_predict(X)
    print(f"k={k}  silhouette={silhouette_score(X, lab, sample_size=5000, random_state=0):.3f}")

K = 5   # set to the best k from above
km = KMeans(K, n_init=10, random_state=0).fit(X)
prof["cluster"] = km.labels_

# Cluster centers in plain %
centers = prof.groupby("cluster")[ZONES].mean().mul(100)
league = prof[ZONES].mean().mul(100)


# ---- Name each cluster after the zones it uses more than the league average ----
def auto_name(row):
    over = (row - league).sort_values(ascending=False)
    top = [z for z in over.index[:2] if over[z] > 2]
    return " + ".join(top) + " heavy" if top else "Balanced"


names = {c: CUSTOM_NAMES.get(c, auto_name(centers.loc[c])) for c in centers.index}
for n in set(names.values()):                      # make duplicate names unique
    dup = [c for c in names if names[c] == n]
    if len(dup) > 1:
        for c in dup:
            names[c] = f"{n} ({centers.loc[c].max():.0f}% {centers.loc[c].idxmax()})"
prof["archetype"] = prof["cluster"].map(names)
ORDER = centers.sort_values("Rim", ascending=False).index.map(names).tolist()   # inside -> outside
COLOR = dict(zip(ORDER, COLORS))

table = centers.rename(index=names).loc[ORDER].round(1)
table.index.name = "archetype"
table["n"] = prof["archetype"].value_counts().reindex(ORDER)
print("\nAverage shot mix per archetype (%):\n", table.to_string())

# Example players per archetype (2025-26, highest volume first)
cur = prof.reset_index()
cur = cur[cur["SEASON"] == "2025-26"]
cur["fga"] = counts.reset_index().loc[cur.index, ZONES].sum(axis=1)
print()
for name in ORDER:
    top = cur[cur["archetype"] == name].nlargest(5, "fga")["PLAYER_NAME"]
    print(f"{name}: {', '.join(top)}")

# Plot 0: what each archetype's shot mix looks like
fig, ax = plt.subplots(figsize=(10, 0.8 * K + 1.5))
left = np.zeros(K)
for z in ZONES:
    vals = table[z].values
    ax.barh(ORDER, vals, left=left, color=ZONE_COLORS[z], edgecolor="white", linewidth=2,
            height=0.6, label=z)
    for i, v in enumerate(vals):
        if v >= 6:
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

# Plot 1: PCA projection, axes described by the zones at each end
pca = PCA(2).fit(X)
pc = pca.transform(X)


def axis_label(i):
    load = pd.Series(pca.components_[i], index=ZONES).sort_values()
    return (f"PC{i + 1} ({100 * pca.explained_variance_ratio_[i]:.0f}% of variation)\n"
            f"← more {' & '.join(load.index[:2])}      more {' & '.join(load.index[::-1][:2])} →")


fig, ax = plt.subplots(figsize=(10, 7))
for name in ORDER:
    m = (prof["archetype"] == name).values
    ax.scatter(pc[m, 0], pc[m, 1], s=5, alpha=0.4, color=COLOR[name], edgecolor="none", label=name)
for name in ORDER:
    m = (prof["archetype"] == name).values
    ax.annotate(name, (pc[m, 0].mean(), pc[m, 1].mean()), ha="center", va="center", fontsize=10,
                fontweight="bold", bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=COLOR[name], lw=1.5))
ax.set_xlabel(axis_label(0))
ax.set_ylabel(axis_label(1))
ax.set_title("Player shot profiles (K-means, PCA view)", loc="left", fontweight="bold")
ax.legend(frameon=False, markerscale=4, loc="upper left", bbox_to_anchor=(1.01, 1))
ax.spines[["top", "right"]].set_visible(False)
ax.grid(color="#eeeeee")
plt.tight_layout()
plt.show()

# Plot 2: how the archetype mix changed over 20 seasons
mix = pd.crosstab(prof.index.get_level_values("SEASON"), prof["archetype"], normalize="index")[ORDER] * 100
years = mix.index.str[:4].astype(int)
fig, ax = plt.subplots(figsize=(12, 6))
for name in ORDER:
    ax.plot(years, mix[name], color=COLOR[name], linewidth=2.2, label=name)
last = mix.iloc[-1].sort_values()                      # end-of-line labels, nudged apart
lo, hi = ax.get_ylim()
gap, placed = (hi - lo) * 0.05, []
for name, v in last.items():
    y = v if not placed else max(v, placed[-1] + gap)
    placed.append(y)
    ax.annotate(f"{name} {v:.0f}%", xy=(years[-1], v), xytext=(years[-1] + 0.4, y),
                va="center", fontsize=9, color=COLOR[name], fontweight="bold")
ax.set_xlim(years[0], years[-1] + 6)
ax.set_xticks(years[::3], mix.index[::3])
ax.set_xlabel("Season")
ax.set_ylabel("% of qualifying players")
ax.set_title("Share of player-seasons by archetype", loc="left", fontweight="bold")
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.12), ncol=min(K, 4))
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="y", color="#e5e5e5")
plt.tight_layout()
plt.show()
