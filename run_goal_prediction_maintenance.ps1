# Run the five-league goal prediction maintenance workflow.
# Run this file from the project root in PowerShell.

$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$PythonExe = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
$Runner = Join-Path $ProjectRoot "scripts\goal_prediction\run_prediction_maintenance.py"

if (-not (Test-Path $PythonExe)) {
    throw "Virtual-environment Python was not found: $PythonExe"
}

if (-not (Test-Path $Runner)) {
    throw "Maintenance runner was not found: $Runner"
}

& $PythonExe $Runner @args

if ($LASTEXITCODE -ne 0) {
    throw "Maintenance workflow failed with exit code $LASTEXITCODE. Check data\goal_prediction\automation_logs\maintenance_runner.log"
}
