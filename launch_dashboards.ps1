$ErrorActionPreference = "Stop"

Set-Location $PSScriptRoot

$python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"

if (!(Test-Path $python)) {
    Write-Host "Python virtual environment not found." -ForegroundColor Red
    exit 1
}

$dashboards = @{
    "1" = @{
        Name = "Multi-League Dashboard (H/D/A)"
        File = "multi_league_dashboard.py"
    }
    "2" = @{
        Name = "Goal Prediction Dashboard"
        File = "goal_prediction_dashboard.py"
    }
    "3" = @{
        Name = "EPL Prediction Dashboard"
        File = "epl_prediction_dashboard.py"
    }
    "4" = @{
        Name = "Upcoming EPL Dashboard"
        File = "upcoming_epl_dashboard.py"
    }
}

while ($true) {
    Clear-Host

    Write-Host "========================================"
    Write-Host "       SOCCER PREDICTION PIPELINE"
    Write-Host "========================================"
    Write-Host ""
    Write-Host "1. Multi-League H/D/A Dashboard"
    Write-Host "2. Goal Prediction Dashboard"
    Write-Host "3. EPL Prediction Dashboard"
    Write-Host "4. Upcoming EPL Dashboard"
    Write-Host "Q. Exit"
    Write-Host ""

    $choice = Read-Host "Select dashboard"

    if ($choice -eq "Q" -or $choice -eq "q") {
        break
    }

    if (!$dashboards.ContainsKey($choice)) {
        Write-Host "Invalid selection." -ForegroundColor Yellow
        Start-Sleep -Seconds 2
        continue
    }

    $selected = $dashboards[$choice]
    $dashboard = Join-Path $PSScriptRoot $selected.File

    if (!(Test-Path $dashboard)) {
        Write-Host "Dashboard file not found: $dashboard" -ForegroundColor Red
        Read-Host "Press Enter to continue"
        continue
    }

    Write-Host ""
    Write-Host "Launching $($selected.Name)..." -ForegroundColor Green

    & $python -m streamlit run $dashboard

    Write-Host ""
    Write-Host "Dashboard stopped."
    Read-Host "Press Enter to return to menu"
}
