param(
    [switch]$SkipDependencyCheck
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$PythonExe = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
$ScriptPath = Join-Path $ProjectRoot "scripts\goal_prediction\run_milestone2_backtesting.py"

Write-Host "============================================================"
Write-Host "FIVE-LEAGUE GOAL MODEL - MILESTONE 2"
Write-Host "============================================================"
Write-Host "Project: $ProjectRoot"

if (-not (Test-Path $ScriptPath)) {
    throw "Milestone 2 script not found: $ScriptPath"
}
if (Test-Path $PythonExe) {
    $Python = $PythonExe
} else {
    $Python = (Get-Command python -ErrorAction Stop).Source
    Write-Warning "Project .venv Python was not found. Using: $Python"
}

if (-not $SkipDependencyCheck) {
    & $Python -c "import numpy, pandas, scipy, sklearn"
    if ($LASTEXITCODE -ne 0) {
        Write-Host "Installing Milestone 2 dependencies..."
        & $Python -m pip install "numpy>=1.26" "pandas>=2.2,<4.0" "scipy>=1.11" "scikit-learn>=1.5,<2.0"
        if ($LASTEXITCODE -ne 0) { throw "Dependency installation failed." }
    }
}

Write-Host ""
Write-Host "Running historical backtesting and calibration..."
& $Python $ScriptPath
if ($LASTEXITCODE -ne 0) {
    throw "Milestone 2 failed. Review the error above; existing project files were not modified."
}

Write-Host ""
Write-Host "Milestone 2 completed. Reports:"
Write-Host (Join-Path $ProjectRoot "data\goal_prediction\milestone2_reports")
