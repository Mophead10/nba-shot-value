# Shot Value in the Modern NBA and the Decline of the Midrange Shot

**Nicolas Slaughter & Adrian Ramirez** · Math 382, California State University, Northridge · Fall 2026

An analysis of about 4.1 million NBA shot attempts (2006–07 through the 2026–27 season so far) asking how shot selection has changed, which players make more than their shots are worth, what shot mix maximizes scoring, and whether shooting data can predict games and the champion.

![76ers midrange share vs. win percentage](figures/sixers_midrange_vs_wins.png)

## Key findings

| Question | Result |
|---|---|
| How fast did the midrange shot decline? | From 33% of shots (2006–07) to 10% (2025–26). A piecewise regression puts the break in **2010–11**, when the decline tripled from 0.5 to 1.6 points per season (R² = 0.97). |
| Better shots or better shooting? | Points per shot rose from 0.994 to 1.091. About **40%** of the gain came from shot selection and **60%** from accuracy, mostly at the rim. |
| Can we model shot difficulty? | A gradient-boosted expected-points (xPts) model, trained on prior seasons and tested on 219,000 shots from 2025–26, reaches AUC 0.665 and is closely calibrated. |
| Is shooting above expected a skill? | Yes, but noisy: year-to-year r = 0.57, and about **290 shots** are needed before it is more signal than noise (Spearman–Brown). Career leader: Nikola Jokić, +19.5 points per 100 shots. |
| Player archetypes | K-means on zone shares finds five shooting types; the midrange-heavy type fell from about a third of players to almost none. |
| Optimal shot mix | Maximizing expected points with diminishing returns (Lagrange/KKT) gives about 38% rim, 15% paint, 4% midrange, 14% corner 3, 29% above-the-break 3, worth roughly +4 points per game. |
| 2026–27 prediction | A pre-game win model plus 10,000 Monte Carlo season simulations (play-in and exact best-of-7 series) favors San Antonio (52%), then Boston (16%). |
| Champion backtest | A conditional-logit model ranked the eventual champion first in 7 of 20 seasons and top three in 12 (leave-one-season-out). |

## Methods

- **Data:** NBA Stats shot-level data via the [shufinskiy/nba_data](https://github.com/shufinskiy/nba_data) archive; current-season shots and scores pulled with [`nba_api`](https://github.com/swar/nba_api).
- **Trend analysis:** piecewise (hinge) linear regression with a least-squares breakpoint; points-per-shot decomposition into mix and accuracy effects.
- **xPts model:** `HistGradientBoostingClassifier` on location, shot type, game clock and season (no player identity), with out-of-fold predictions grouped by season; compared with logistic regression and a zone baseline.
- **Reliability:** year-to-year correlation and split-half reliability corrected with Spearman–Brown; n₅₀ = n(1 − r)/r.
- **Archetypes:** K-means on standardized zone shares (k chosen with silhouette scores), visualized with PCA.
- **Optimization:** maximize Σ sᵢ(cᵢ + bᵢsᵢ) subject to Σ sᵢ = 1 and historical bounds, solved with SciPy and checked against the KKT condition cᵢ + 2bᵢsᵢ = λ.
- **Prediction:** logistic pre-game model with season-to-date features shrunk toward last season, (n·cur + K·prev)/(n + K) with K = 10; Monte Carlo season simulation.

## Repository layout

```
src/
  load_nba_shots.py            1. download 2006-07 to 2025-26 shots -> shots/all_shots.parquet
  get_current_season.py        2. (run locally) pull 2026-27 shots and scores with nba_api
  merge_current_season.py      3. add 2026-27 shots to all_shots.parquet
  xpts_analysis.py             4. xPts model, calibration, PAE leaderboards, reliability, shot charts
  player_archetypes.py         K-means + PCA player archetypes
  archetypes_labeled.py        archetypes with auto-named clusters and labeled charts
  optimal_shot_mix_closest.py  optimal mix (KKT) and the teams closest to it
  current_season_shot_mix.py   2026-27 optimum with bootstrap ranges
  optimal_threes.py            optimal three- vs two-point split
  predict_games.py             pre-game win-probability model
  simulate_season.py           2026-27 Monte Carlo season and playoff simulation
notebooks/
  nba_shot_value.ipynb         full Colab notebook, including league trends, the
                               breakpoint regression and the champion model
figures/                       charts used in the presentation
```

## How to run

```bash
pip install -r requirements.txt
python src/load_nba_shots.py           # about 4M rows; takes a few minutes
python src/xpts_analysis.py            # writes shots/shots_with_xp.parquet (10-20 min)
python src/optimal_shot_mix_closest.py
python src/simulate_season.py
```

The scripts are written as `# %%` cells and also run in Google Colab or a Jupyter notebook. Data files are not committed; the loader recreates them.

## Limitations

The shot data has no defender, shot-clock or free-throw information; optimal-mix slopes are associations, not causal effects; only 20 past champions are available for the backtest; the 2026–27 results use a small early-season sample; and the models use regular-season games only.
