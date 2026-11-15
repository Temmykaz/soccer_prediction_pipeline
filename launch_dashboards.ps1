$ErrorActionPreference = "Stop"

Set-Location $PSScriptRoot

$python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"

if (!(Test-Path $python)) {
    Write-Host "Python virtual environment not found at .venv" -ForegroundColor Red
    exit 1
}

$dashboards = @{
    "1" = @{
        Name = "Unified Soccer Analytics Portal (Modern Flagship)"
        File = "unified_dashboard.py"
    }
    "2" = @{
        Name = "Goal & Scoreline Intelligence Dashboard (Modern)"
        File = "goal_prediction_dashboard.py"
    }
    "3" = @{
        Name = "Multi-League H/D/A Outcome Dashboard (Modern)"
        File = "multi_league_dashboard.py"
    }
    "4" = @{
        Name = "EPL Prediction Dashboard"
        File = "epl_prediction_dashboard.py"
    }
    "5" = @{
        Name = "Upcoming EPL Dashboard"
        File = "upcoming_epl_dashboard.py"
    }
}

while ($true) {
    Clear-Host

    Write-Host "==========================================================" -ForegroundColor Cyan
    Write-Host "         SOCCER INTELLIGENCE & PREDICTION PIPELINE         " -ForegroundColor Yellow
    Write-Host "==========================================================" -ForegroundColor Cyan
    Write-Host ""
    Write-Host "  1. ⚽ Unified Soccer Analytics Portal (Modern Flagship)" -ForegroundColor Green
    Write-Host "  2. 🎯 Goal & Scoreline Intelligence Dashboard (Modern)"
    Write-Host "  3. 🏆 Multi-League H/D/A Outcome Dashboard (Modern)"
    Write-Host "  4. 📊 EPL Residual Walk-Forward Dashboard"
    Write-Host "  5. 📅 Upcoming EPL Single-League Dashboard"
    Write-Host "  Q. Exit"
    Write-Host ""

    $choice = Read-Host "Select dashboard [1-5 or Q]"

    if ($choice -eq "Q" -or $choice -eq "q") {
        break
    }

    if (!$dashboards.ContainsKey($choice)) {
        Write-Host "Invalid selection. Please choose between 1 and 5 or Q." -ForegroundColor Yellow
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
    Write-Host "Running: streamlit run $($selected.File)" -ForegroundColor DarkGray
    Write-Host ""

    & $python -m streamlit run $dashboard

    Write-Host ""
    Write-Host "Dashboard stopped." -ForegroundColor DarkYellow
    Read-Host "Press Enter to return to menu"
}
