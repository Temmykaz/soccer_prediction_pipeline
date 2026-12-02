# Set UTF-8 encoding for console output
try {
    [Console]::OutputEncoding = [System.Text.Encoding]::UTF8
    $OutputEncoding = [System.Text.Encoding]::UTF8
} catch {}

$ErrorActionPreference = "Stop"

Set-Location $PSScriptRoot

$python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"

if (!(Test-Path $python)) {
    Write-Host "[ERROR] Python virtual environment not found at .venv" -ForegroundColor Red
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
    Write-Host "  [1] UNIFIED    - Soccer Analytics Portal (Modern Flagship)" -ForegroundColor Green
    Write-Host "  [2] GOALS      - Goal & Scoreline Intelligence Dashboard" -ForegroundColor Cyan
    Write-Host "  [3] OUTCOMES   - Multi-League H/D/A Outcome Dashboard" -ForegroundColor Blue
    Write-Host "  [4] BACKTEST   - EPL Residual Walk-Forward Dashboard" -ForegroundColor Magenta
    Write-Host "  [5] FIXTURES   - Upcoming EPL Single-League Dashboard" -ForegroundColor DarkCyan
    Write-Host "  [Q] EXIT       - Exit to Terminal" -ForegroundColor Gray
    Write-Host ""

    $choice = Read-Host "Select dashboard [1-5 or Q]"

    if ($choice -eq "Q" -or $choice -eq "q") {
        Write-Host "Exiting dashboard launcher. Goodbye!" -ForegroundColor DarkGray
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
