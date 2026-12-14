"""
Download 2026-27 shots and game scores from NBA.com.
Run this on YOUR OWN COMPUTER (Jupyter, VS Code or a terminal), not in Colab:
NBA.com blocks requests from cloud servers.

Setup:   pip install nba_api pandas pyarrow
Run:     python get_current_season.py

Output (upload both to Colab's shots/ folder, or to the Drive folder you use):
    shots_2026-27.parquet    every shot so far, same columns as the archive files
    scores_2026-27.parquet   final score of every game so far (GAME_ID, a = away, h = home)
Takes about 1-2 minutes. Rerun any time to pick up new games.
"""

import time

import pandas as pd
from nba_api.stats.endpoints import leaguegamelog, shotchartdetail
from nba_api.stats.static import teams

SEASON = "2026-27"
DELAY = 1.0

# ---- Shots: one request per team -------------------------------------------------
frames = []
for i, t in enumerate(teams.get_teams(), 1):
    for attempt in range(4):
        try:
            df = shotchartdetail.ShotChartDetail(
                team_id=t["id"], player_id=0, season_nullable=SEASON,
                season_type_all_star="Regular Season",
                context_measure_simple="FGA",          # all attempts, not just makes
                timeout=60).get_data_frames()[0]
            break
        except Exception as e:
            print(f"  retry {attempt + 1} for {t['abbreviation']} ({e})")
            time.sleep(DELAY * 2 ** (attempt + 1))
    else:
        raise RuntimeError(f"Could not download {t['full_name']}")
    frames.append(df)
    print(f"{i:2d}/30 {t['abbreviation']}: {len(df):,} shots")
    time.sleep(DELAY)

shots = pd.concat(frames, ignore_index=True).drop_duplicates(["GAME_ID", "GAME_EVENT_ID"])
shots["GAME_ID"] = pd.to_numeric(shots["GAME_ID"])          # match the archive's format
shots["GAME_DATE"] = pd.to_numeric(shots["GAME_DATE"])
shots.to_parquet(f"shots_{SEASON}.parquet", index=False)
print(f"\nSaved {len(shots):,} shots from {shots['GAME_ID'].nunique()} games")

# ---- Final scores: one row per team per game ---------------------------------------
log = leaguegamelog.LeagueGameLog(season=SEASON, season_type_all_star="Regular Season",
                                  player_or_team_abbreviation="T").get_data_frames()[0]
log["GAME_ID"] = pd.to_numeric(log["GAME_ID"])
log["home"] = log["MATCHUP"].str.contains(" vs. ")           # "BOS vs. NYK" = home game
scores = (log[log["home"]][["GAME_ID", "PTS"]].rename(columns={"PTS": "h"})
          .merge(log[~log["home"]][["GAME_ID", "PTS"]].rename(columns={"PTS": "a"}), on="GAME_ID"))
scores = scores[["GAME_ID", "a", "h"]]
scores.to_parquet(f"scores_{SEASON}.parquet", index=False)
print(f"Saved final scores for {len(scores)} games (through {log['GAME_DATE'].max()})")
