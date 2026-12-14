"""
Run in Colab AFTER uploading shots_2026-27.parquet and scores_2026-27.parquet into
the shots/ folder. Adds this season's shots to shots/all_shots.parquet.
Then rerun xpts_analysis.py, then simulate_season.py.
"""
import pandas as pd

SEASON = "2026-27"
old = pd.read_parquet("shots/all_shots.parquet")
old = old[old["SEASON"] != SEASON]                     # safe to rerun with newer data
new = pd.read_parquet(f"shots/shots_{SEASON}.parquet")
new["SEASON"] = SEASON
new = new[[c for c in old.columns if c in new.columns]]
for c in ["GAME_ID", "GAME_DATE"]:                     # same types as the archive data
    old[c], new[c] = pd.to_numeric(old[c]), pd.to_numeric(new[c])

combined = pd.concat([old, new], ignore_index=True)
combined.to_parquet("shots/all_shots.parquet", index=False)
print(combined.groupby("SEASON").size().tail(3).to_string())
print(f"Total: {len(combined):,} shots")
