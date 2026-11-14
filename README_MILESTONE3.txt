FIVE-LEAGUE GOAL MODEL — MILESTONE 3
Advanced Walk-Forward Validation and Model Optimization

WHAT THIS PACKAGE DOES
- Runs expanding-window, season-by-season walk-forward evaluation for EPL,
  La Liga, Bundesliga, Serie A and Ligue 1.
- Compares Poisson Regression, Random Forest and Dixon-Coles.
- Uses the season before each test season as validation.
- Tests the 2023, 2024 and 2025 season-start years (2023/24, 2024/25,
  2025/26 where data exists).
- Selects a candidate using validation combined-goals MAE, with outcome
  log loss as the tie-breaker.
- Experiments with no calibration, temperature scaling and multinomial
  logistic calibration. Calibration is fitted on the early 60% of validation
  and selected on the later 40%; the selected method is refitted on all
  validation predictions before application to the future test season.
- Reports test metrics only after all decisions for that fold are fixed.

IMPORTANT SAFEGUARDS
- Does NOT load, overwrite, retrain in-place, or deploy your existing model
  binaries in models/goal_prediction.
- Does NOT overwrite the existing Milestone 2 reports.
- Writes only to data/goal_prediction/milestone3_reports/.
- Does NOT modify your H/D/A system, dashboards, or upcoming prediction files.
- Requires the goal_train.csv, goal_validation.csv, goal_test.csv and
  metadata.json files for each league, already present in your project.

INSTALLATION
1. Extract this ZIP into the root of your existing
   soccer_prediction_pipeline project folder.
2. Allow Windows to merge the scripts folder and add the new files.
   The package adds a separate support module and runner; it does not replace
   your existing Milestone 2 runner.
3. Keep your existing .venv. Required packages are numpy, pandas, scipy and
   scikit-learn, which are already used by your goal-model pipeline.

RUN
Open PowerShell in the project root and run:

  powershell.exe -NoProfile -ExecutionPolicy Bypass -File ".\run_milestone3.ps1"

OUTPUTS
  data/goal_prediction/milestone3_reports/
    milestone3_summary.json
    milestone3_summary.html
    walkforward_production_readiness.csv
    walkforward_model_stability.csv
    all_leagues_walkforward_validation.csv
    all_leagues_walkforward_test.csv
    <league>/walkforward_validation_metrics.csv
    <league>/walkforward_test_metrics.csv
    <league>/walkforward_fold_report.json

HOW TO READ THE RESULTS
- The validation-selected model is a candidate, not an automatic deployment
  decision.
- A calibration method is retained only if it wins on the later validation
  block. Test performance is reported as an untouched future check.
- Compare model consistency across folds, not just the best single fold.
- A method that improves one fold but degrades others should not be deployed
  without further investigation.
- The script is a historical expanding-window seasonal backtest, not an
  intra-season weekly retraining simulation.

After it finishes, ZIP the report directory and share it for a production
readiness audit. No production model should be replaced until that audit.
