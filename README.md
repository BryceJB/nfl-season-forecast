# NFL Season Forecast

A reproducible analysis of NFL team strength and end-of-season outcomes, with a separate historical-comparables study of the Philadelphia Eagles.

**Snapshot:** 2026 season through Week 4. **Historical data:** 2003–2025. These are saved research results, not a live updating forecast.

## Project question

Which teams are better or worse than their records suggest, and how uncertain are their final records?

The project goes beyond win rate by examining scoring margins, yards gained and allowed, yards per play, passing and rushing expected points added (EPA), turnovers, sacks, opponent strength, drive efficiency and special teams. It compares model families and simulates the remaining schedule to estimate a distribution of final records for every team.

## Start here

- [Latest NFL report](reports/NFL_2026_Analysis.html): text-based analysis with charts, model comparisons, version history and change-impact ledger. Download and open the HTML in a browser.
- [Eagles historical comparison](reports/Eagles_Historical_Comparables.docx): standalone five-page report examining the closest historical 2–2 teams.
- [Team forecast summaries](nfl_analysis/version5_results/2026_record_summary.csv).
- [Remaining-game probabilities](nfl_analysis/version5_results/2026_remaining_game_probabilities.csv).
- [Full final-record distributions](nfl_analysis/version5_results/2026_record_distribution.csv).
- [Special teams rankings](nfl_analysis/version4_results/2026_special_teams_rankings.csv).
- [Detailed methods and earlier phases](nfl_analysis/README.md).

## Approach

1. Build historical checkpoint features using only games completed by each checkpoint, with chronological training on earlier seasons.
2. Compare record-only and efficiency-based models, then add opponent adjustment, shrinkage toward prior information, passing/rushing matchups and drive efficiency.
3. Evaluate special teams and additional model families: logistic regression, elastic-net logistic regression, random forest, extra trees and gradient boosting variants.
4. Retain the core logistic model under the development-set selection rule rather than selecting whichever model happens to lead on evaluation data.
5. Run 256,000 simulated seasons: 64 bootstrap fits with 4,000 outcome draws per fit. Each remaining matchup produces one shared outcome for its two teams.
6. Match the Eagles to historical teams using early metrics before examining those teams’ final outcomes.

## Main findings

More features and more complex algorithms did not reliably improve the selected baseline. Extra trees had a small Week 4 evaluation advantage, but uncertainty included zero and its development performance did not justify replacing the core model.

For Philadelphia, the point model projects 8.32 wins, with 8–9 the most likely individual record. The closest 20 historical 2–2 teams averaged 7.90 wins after normalizing their remaining performance to a 17-game schedule. That broadly supports the central forecast, while the historical matches show more downside than the simulation. Historical frequencies are contextual evidence, not calibrated probabilities or independent validation.

## Repository contents

| Directory | Contents |
| --- | --- |
| `reports/` | Copies of the latest main report and separate Eagles document |
| `nfl_analysis/` | Analysis and validation scripts, frozen inputs, manifests and all five result phases |
| `eagles_comparables/` | Matching code, report builder, all 222 eligible teams, closest 20, sensitivity tables and chart |
| `archives/` | Original downloadable project archives, preserved for completeness |

The original folder relationships are retained so the Eagles scripts can locate the NFL inputs. The archives duplicate some extracted files intentionally. Temporary rendering images, Python caches and local environment files are excluded.

## Reproduce

Use Python 3.12 and create a virtual environment from the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows, activate with `.venv\Scripts\activate`.

Validate the saved outputs without refitting:

```bash
cd nfl_analysis
python validate_model_types.py
python validate_monte_carlo.py
cd ..
```

Rebuild the final model comparison and Monte Carlo analysis:

```bash
cd nfl_analysis
python model_types.py
python validate_model_types.py
python monte_carlo.py
python validate_monte_carlo.py
cd ..
python eagles_comparables/analyze_comparables.py
python eagles_comparables/build_report.py
```

Saved inputs allow analysis without downloading new data; installing dependencies requires access to a package index. Model comparison and simulation can take time. Scripts write results in their original output directories. The Eagles builder writes its DOCX and analysis ZIP at the repository root. Refresh `reports/` copies deliberately after reviewing new results.

Earlier phases can be reproduced using the commands in `nfl_analysis/README.md`. Fetch scripts are optional and are not part of offline reproduction. Updating to a later week requires updating configuration, coverage assertions and source snapshots; running a fetch script alone is not a complete refresh.

## Version history

| Stage | Change | Result |
| --- | --- | --- |
| V1 | Record and efficiency pilot | Established historical baselines; broad features did not show a decisive gain |
| V2 | Opponent adjustment, shrinkage and uncertainty calibration | Similar point error; wider calibrated intervals improved historical coverage |
| V3 | Matchup and drive features, recency and market benchmarks | Compared added information chronologically; retained a simple selected model |
| V4 | Special teams rankings and seven model specifications | Core logistic retained; no change to current expected wins |
| V5 | Full Monte Carlo record distributions | Added remaining-game probabilities and final-record uncertainty |
| Eagles V1 | Outcome-blind historical matching | Added 7.90-win benchmark and downside warning; main forecast unchanged |
| Repository packaging | README, dependencies, file organization | No retraining or changes to saved predictions |

See the [change-impact ledger](nfl_analysis/version5_results/change_impact_ledger.csv) and [version history](nfl_analysis/version5_results/version_history.csv) for detailed comparisons.

## Interpretation and limitations

- Historical evaluation is chronological, but earlier retrospective findings had already been inspected; it is not a fully blind holdout.
- Simulations omit future ties and do not dynamically update strength after simulated games. They cannot capture every source of uncertainty.
- A small binomial Monte Carlo error describes outcome sampling conditional on the fitted probability mixture. It does **not** measure model error, calibration error or uncertainty from using only 64 bootstrap fits. Earlier archived wording about Monte Carlo precision should be read with this distinction.
- Injury scenarios are illustrative, not validated player-availability forecasts. Historical revised EPA inputs and final schedule files limit strict reconstruction of information available at the original date.
- Special teams rankings use this project’s net EPA metric, not an external consensus ranking, and are noisy after four games.
- Eagles neighbors depend on judgment-based feature weights and cohort choices. They overlap the model’s historical training data and do not provide independent validation.
- Earlier postseason estimates use documented tiebreak approximations. Final-record probabilities should not be confused with fully calibrated playoff or championship odds.

## Data attribution

Source data are provided by nflverse contributors. Exact source URLs and hashes are preserved in the project manifests.

- [nflverse schedules](https://github.com/nflverse/nfldata)
- [nflverse data](https://github.com/nflverse/nflverse-data)
- [Team statistics documentation](https://nflreadr.nflverse.com/reference/load_team_stats.html)

Upstream data retain their applicable licenses and terms. No blanket license is asserted over third-party data. This project is not affiliated with the NFL or the Philadelphia Eagles.
