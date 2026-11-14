$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
$Script = Join-Path $ProjectRoot "scripts\goal_prediction\run_milestone3_walkforward.py"

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "FIVE-LEAGUE GOAL MODEL - MILESTONE 3" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "Project: $ProjectRoot"

if (-not (Test-Path $Python)) {
    throw "Project virtual environment not found: $Python. Activate/create .venv and install the project's requirements first."
}
if (-not (Test-Path $Script)) {
    throw "Milestone 3 script not found: $Script"
}

Push-Location $ProjectRoot
try {
    & $Python $Script
    if ($LASTEXITCODE -ne 0) {
        throw "Milestone 3 failed with exit code $LASTEXITCODE. Check the error above and milestone3_summary.json if it was created."
    }
}
finally {
    Pop-Location
}

Write-Host "`nMilestone 3 completed. Reports are in data\goal_prediction\milestone3_reports" -ForegroundColor Green
