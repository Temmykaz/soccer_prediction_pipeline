FIVE-LEAGUE SOCCER GOAL PIPELINE — MILESTONE 2
================================================

WHAT THIS PACKAGE DOES
----------------------
1. Historical out-of-sample evaluation for all five leagues.
2. Compares three candidate models:
   - Feature-based Poisson regression
   - Feature-based Random Forest
   - Team-strength Dixon-Coles model
3. Evaluates expected-goals MAE and RMSE, Poisson deviance,
   H/D/A log loss, Brier score, accuracy, scoreline log loss,
   and exact-score accuracy.
4. Fits a scalar probability temperature on the VALIDATION split only,
   then reports calibrated H/D/A probabilities on the untouched TEST split.
5. Selects one model per league using validation combined-goals MAE
   (H/D/A validation log loss is the tie-breaker).
6. Writes CSV, JSON, and HTML reports.

IMPORTANT SAFETY / DATA PROTOCOL
--------------------------------
- Existing models/ are NOT required.
- Existing models/ are NOT loaded, replaced, or retrained.
- Existing H/D/A scripts and dashboards are NOT modified.
- The live goal prediction CSVs are NOT modified.
- The script reads only:
  data/goal_prediction/{league}/goal_train.csv
  data/goal_prediction/{league}/goal_validation.csv
  data/goal_prediction/{league}/goal_test.csv
  data/goal_prediction/{league}/metadata.json
- Models are fitted on TRAIN only.
- VALIDATION is used for model selection and probability temperature scaling.
- TEST is held out until final evaluation.
- Outputs are written to a new folder:
  data/goal_prediction/milestone2_reports/

NOTE: The existing feature CSVs are assumed to have been generated without
using future match results. The package checks chronological split boundaries,
but cannot reconstruct or independently prove the historical feature-generation
process from these split files alone. Review the original feature builder if
you need a separate audit of feature-time leakage.

INSTALL / RUN (WINDOWS)
-----------------------
1. Extract this ZIP into the ROOT of your existing project folder, preserving
   the folder structure. Merge the included scripts folder with your existing
   scripts folder when Windows asks.
2. Confirm your project .venv exists. If it does not, activate/create it using
   your project's normal setup.
3. Open PowerShell in the project root.
4. Run:

   powershell.exe -NoProfile -ExecutionPolicy Bypass -File ".\run_milestone2.ps1"

The runner prefers:
   .venv\Scripts\python.exe

If the required packages are missing, it installs:
   numpy, pandas, scipy, scikit-learn

You can also run it directly after activating the venv:

   python .\scripts\goal_prediction\run_milestone2_backtesting.py

OUTPUT FILES
------------
data/goal_prediction/milestone2_reports/
  milestone2_summary.html
  milestone2_summary.json
  all_leagues_test_comparison.csv
  league_model_selection.csv
  <league>/
    validation_model_comparison.csv
    test_model_comparison.csv
    test_match_predictions.csv
    calibration_report.json
    league_report.json

MODEL INTERPRETATION
--------------------
- Lower MAE, RMSE, Poisson deviance, log loss, Brier score and ECE are better.
- Higher outcome accuracy and exact-score accuracy are better.
- The selected model is chosen using validation results, not test results.
- The test comparison still shows all three models for transparent review.
- Probability temperature scaling is a single scalar fitted on validation data.
  It is a calibration method, not a guarantee that probabilities are calibrated.
- The Dixon-Coles model is fitted from team-level goal results in the training
  split; it does not use the feature-based model's form/Elo columns.

TROUBLESHOOTING
---------------
- If PowerShell blocks the script, use the exact command above; it bypasses
  policy for this one process only and does not change your machine policy.
- If a league reports a split-order error, do not edit the dates manually.
  Inspect that league's metadata and split CSVs first.
- If the optimizer reports a convergence warning, the report records the
  optimizer status. Review the league's Dixon-Coles parameters before relying
  on that model.
- Keep a backup of your project before merging any package, as good practice.
