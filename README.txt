FIVE-LEAGUE GOAL PREDICTION AUTOMATION
=====================================

FILES
-----
1. run_prediction_maintenance.py
   Place in:
   scripts\goal_prediction\

2. run_goal_prediction_maintenance.ps1
   Place in:
   project root (next to goal_prediction_dashboard.py)

WHAT IT DOES
------------
Runs the existing workflow in order:
1. Captures a prediction snapshot if the two prediction CSV files have changed.
2. Runs evaluate_prediction_history.py.
3. Runs monitor_prediction_performance.py.
4. Checks that the expected reports exist and the JSON reports are valid.

It avoids duplicate snapshots when the current prediction CSV files are byte-for-byte
identical to files already stored in a previous snapshot.

It does not train models, alter prediction files, modify dashboards, or change the
existing H/D/A system.

INSTALL
-------
Copy the Python file to:
scripts\goal_prediction\run_prediction_maintenance.py

Copy the PowerShell file to the project root:
run_goal_prediction_maintenance.ps1

RUN
---
From the project root in PowerShell:

.\run_goal_prediction_maintenance.ps1

Alternative, with the virtual environment activated:

python .\scripts\goal_prediction\run_prediction_maintenance.py

Optional arguments:

Skip snapshot capture and only refresh evaluation/monitoring:
.\run_goal_prediction_maintenance.ps1 --skip-snapshot

Force a new snapshot even if the prediction files have not changed:
.\run_goal_prediction_maintenance.ps1 --force-snapshot

LOG
---
Each run appends to:
data\goal_prediction\automation_logs\maintenance_runner.log

IMPORTANT
---------
The runner assumes the following existing files are present:
- scripts\goal_prediction\capture_prediction_snapshot.py
- scripts\goal_prediction\evaluate_prediction_history.py
- scripts\goal_prediction\monitor_prediction_performance.py

It also expects the existing combined prediction files:
- data\goal_prediction\predictions\five_league_goal_predictions_2627.csv
- data\goal_prediction\predictions\five_league_scoreline_probabilities_2627.csv

The runner is an orchestration tool. It does not schedule itself automatically.
You can run it manually or configure Windows Task Scheduler later, after confirming
that the workflow works correctly on your machine.
