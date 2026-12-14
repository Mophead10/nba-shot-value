"""
Step 1. Download every regular-season shot from 2006-07 to 2025-26.

Source: the public shufinskiy/nba_data archive on GitHub, which mirrors the
NBA Stats ShotChartDetail endpoint (nba_api is blocked from most cloud
servers, so the archive is used instead). Season 2006 means 2006-07.

Output: shots/all_shots.parquet  (about 4 million rows)
"""
import os
import tarfile
from io import BytesIO
from urllib.request import urlopen

import pandas as pd

FIRST_SEASON, LAST_SEASON = 2006, 2025
URL = "https://github.com/shufinskiy/nba_data/raw/main/datasets/shotdetail_{year}.tar.xz"

os.makedirs("shots", exist_ok=True)
frames = []
for year in range(FIRST_SEASON, LAST_SEASON + 1):
    with urlopen(URL.format(year=year)) as r:
        raw = r.read()
    with tarfile.open(fileobj=BytesIO(raw), mode="r:xz") as tar:
        member = [m for m in tar.getmembers() if m.name.endswith(".csv")][0]
        season = pd.read_csv(tar.extractfile(member), low_memory=False)
    season["SEASON"] = f"{year}-{str(year + 1)[-2:]}"
    frames.append(season)
    print(season["SEASON"].iat[0], f"{len(season):,} shots")

shots = pd.concat(frames, ignore_index=True)
shots.to_parquet("shots/all_shots.parquet", index=False)
print(f"Saved {len(shots):,} shots to shots/all_shots.parquet")
