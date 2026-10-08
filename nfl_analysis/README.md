# NFL 2026 team success analysis

Frozen analysis as of October 7, 2026, through Week 4.

Open `version5_results/NFL_2026_Analysis.html` for the latest report. Version 4
remains in `version4_results/NFL_2026_Analysis.html`, Phase 3 remains in
`matchup_results/NFL_2026_Analysis.html`, Phase 2 remains in
`refined_results/NFL_2026_Analysis.html`, and the original
pilot remains in `results/NFL_2026_Analysis.html`. The main table covers all
32 teams, and supporting CSVs provide yards gained/allowed, yards per play,
winning and losing margins, turnovers, sacks, EPA, historical associations,
backtests, remaining-game probabilities and approximate postseason odds.

## Reproduce the saved run

Use Python with the packages in `requirements.txt`, then run:

```sh
python model_types.py
python validate_model_types.py
python monte_carlo.py
python validate_monte_carlo.py
```

The saved inputs are included; running the analysis requires no network access.
Run `python analyze.py` only to recreate the original pilot.
Run `python refine.py` and `python validate_refinement.py` to reproduce Phase 2.
Run `python matchups.py` and `python validate_matchups.py` to reproduce Phase 3.
`fetch_nfl_data.py` can refresh public source files after deleting or moving the
old `data/` snapshots. The saved run intentionally remains frozen. Updating the season, cutoff or as-of date also requires editing the
analysis configuration and coverage assertions.

## Phase 5 interpretation

Version 5 converts the selected core-logistic remaining-game probabilities
into full final-record distributions. Sixty-four fits resample historical
training seasons and the 64 completed 2026 games. Each fit generates 4,000
complete seasons, producing 256,000 paths across all 208 remaining games.
Future ties are not simulated.

`2026_remaining_game_probabilities.csv` contains central home/away percentages
and 10th–90th percentile home-probability ranges for every remaining matchup.
`2026_record_distribution.csv` contains every attainable final record and its
probability for every team. `2026_record_summary.csv` gives each team's modal
record, modal probability, simulation mean, 10th–90th percentile win range and
chance of at least 10 wins. The Monte Carlo maximum standard error is under
0.10 percentage points.

The simulation changes uncertainty reporting, not model selection or point
forecasts. Games are conditionally independent within a sampled probability
fit; sharing the same sampled fit induces parameter correlation across a
season. Strengths are not dynamically re-estimated after simulated games.

## Phase 4 interpretation

Version 4 adds a 1–32 special-teams ranking based on net special-teams EPA per
game. Each team also receives a 10th–90th percentile range from resampling its
four completed games, net EPA per special-teams play and the expected-win
change from adding special teams to an otherwise identical matchup/drive model.
The ranking is descriptive and highly uncertain after four games.

Seven model specifications are evaluated at Weeks 4, 6, 8 and 10: the core
logistic baseline, rich-input logistic regression, elastic-net logistic
regression, random forest, extremely randomized trees, gradient boosting and
histogram gradient boosting. Every non-core specification receives the same
rich inputs, allowing algorithm effects to be separated from feature effects.
Hyperparameters are fixed and home/away prediction symmetry is enforced.

The existing development rule retained the core logistic model at all four
checkpoints. Extra trees had the lowest Week-4 evaluation MAE, improving by
0.029 wins per team, but its six-season cluster-bootstrap interval crossed
zero and it performed worse than the core model in development. It therefore
does not replace the production forecast. Current expected wins are unchanged.

The Version 4 report is text-first with two charts, a complete version history
and a change-impact ledger covering every tested analytical addition. Outputs
include `2026_special_teams_rankings.csv`, `model_family_comparison.csv`,
`change_impact_ledger.csv`, chronological forecasts and validation receipts.

## Phase 3 interpretation

Nine candidates are tested separately at Weeks 4, 6, 8 and 10: the existing
opponent-adjusted/shrunken baseline; passing/rushing matchups; drive efficiency;
their combination; four-week half-life recency weighting; added special teams;
a past-closing-line benchmark; all inputs plus past lines; and nonlinear
histogram gradient boosting. The nonlinear comparator uses scikit-learn with
fixed complexity and no random early-stopping validation split.

At each checkpoint, development years 2012–2016 select the simplest candidate
within 0.03 final wins of the best MAE. Calibration uses 2017–2019; evaluation
uses 2020–2025. Every yearly model trains exclusively on earlier seasons.
There are 192 unique evaluation team-seasons and 768 correlated checkpoint
forecasts per candidate. Earlier retrospective results were already inspected;
this is not a blind holdout. See `matchup_results/evidence.json` for selection
and season-cluster uncertainty, and `model_comparison.csv` for every candidate.

Passing and rushing EPA ratings adjust for opponents. Neutral drives start
with win probability from 5% to 95%; kneel-only possessions are excluded.
Offensive points per drive include attached conversions. Drive ratings adjust
jointly for opponents and starting field position. Sustained drives have two
or more first downs. Past-line features use only completed-game closing lines
at the checkpoint; future lines never enter any predictor. They are an
external-information benchmark, separate from statistics-only models.

The current forecast remains through Week 4. Its simulation resamples
training seasons and observed games in 64 strength fits, with 200 outcome draws
each. Calibrated marginal 80% win ranges use the selected model's historical
2017–2025 errors; simulated playoff probabilities are not separately calibrated.
Future ties remain ignored, and the postseason engine records deep tiebreak
fallbacks. Historical final fixture lists and revised EPA/WP inputs limit strict
reconstruction of the information available at the original prediction time.

`fetch_drive_features.py` reproducibly creates checkpoint summaries and drive
inputs from nflverse play-by-play. Saved CSVs, definitions, source URLs and
hashes are included; `checkpoint_feature_manifest.json` documents extraction.
`validation_audit.json` records score-attribution, future-information leakage,
opponent-swap symmetry and league-total checks. The saved analysis runs offline.

## Phase 2 interpretation

The refinement adds opponent-adjusted offense/defense ratings, early-season
shrinkage, neutral-situation play efficiency, success rates and explosive-play
rates. Model selection uses 2012–2016; interval calibration uses 2017–2019;
evaluation uses 2020–2025. These chronological splits prevent future-result
leakage. Earlier pilot aggregate results were already visible, so this should
not be described as a blind research holdout.

Current uncertainty includes 96 bootstraps of training seasons and observed
current games, plus 200 season draws per bootstrap. Calibrated marginal ranges
are validated separately. The selected model has essentially the same final-win
error as the pilot on the same evaluation years. Nominal 80% fixed-strength
intervals had 72.9% coverage; calibrated intervals had 88.0%, with wider ranges.

Postseason selection implements head-to-head, division/common/conference
records, strength of victory and strength of schedule, with appropriate
multi-team restart and same-division wild-card handling. Deeper point-ranking,
net-point, touchdown and coin-toss steps use a measured random fallback.
Future ties remain ignored. Actual playoff fields and division champions for
2020–2025 match the implemented rules without deep fallbacks.

The current Week-5 QB injury snapshot lacks publication timestamps and final
availability probabilities. Illustrative one/four-game quarterback stress
scenarios are included for every team. They do not change baseline forecasts
and must not be presented as validated backup effects or absence predictions.
Historical timestamped injuries and empirical replacement effects remain open.

Play summaries are cached in `data/play_features_*.csv`; extraction is reproducible
with `fetch_play_features.py`. Definitions and hashes are saved separately in
`play_feature_manifest.json`. All-play QB summaries identify the most observed
quarterback, while neutral play features drive the efficiency analysis.

## Original pilot interpretation

The historical study uses 2003–2025; 2002 was excluded after discovering eight
missing Jacksonville team-game box scores. Held-out forecasts cover 2015–2025,
with each year trained only on earlier seasons. No future scores, betting lines
or future box-score metrics are features. Model parameters are fixed.

Expected final wins are win equivalents (ties count as half a win). Current
postseason odds use 30,000 simulations with fixed team strengths and simplified
tiebreakers; future ties are ignored. These postseason probabilities are
exploratory, not separately backtested or calibrated. They do not implement the
full official NFL tiebreak procedure.

The broad efficiency model only slightly improved final-win MAE relative to the
record-only statistical model. Its season-bootstrap interval includes zero.
The scoring-and-history model performed slightly better than the broader model
in this historical comparison. The broad forecast is retained as a prespecified
pilot, not advertised as the best validated model.

Current injuries, quarterback availability, play-level success rate, garbage-time
filtering and red-zone efficiency are not yet modeled. Net yards per play and EPA
are informative box-score summaries, not substitutes for those extensions.

## Attribution

Source data: nflverse contributors. Source URLs and exact file hashes appear in
`data_manifest.json`. See the public source repositories for licenses and terms:

- https://github.com/nflverse/nfldata
- https://github.com/nflverse/nflverse-data
- https://nflreadr.nflverse.com/reference/load_team_stats.html
