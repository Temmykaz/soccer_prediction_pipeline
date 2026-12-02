"""
Interactive Terminal Dashboard Launcher
Cross-platform, UTF-8 clean launcher for all Soccer Intelligence Dashboards.
"""

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PYTHON = ROOT / ".venv" / "Scripts" / "python.exe"
if not PYTHON.exists():
    PYTHON = Path(sys.executable)

DASHBOARDS = {
    "1": ("Unified Soccer Analytics Portal (Modern Flagship)", "unified_dashboard.py"),
    "2": ("Goal & Scoreline Intelligence Dashboard (Modern)", "goal_prediction_dashboard.py"),
    "3": ("Multi-League H/D/A Outcome Dashboard (Modern)", "multi_league_dashboard.py"),
    "4": ("EPL Residual Walk-Forward Dashboard", "epl_prediction_dashboard.py"),
    "5": ("Upcoming EPL Single-League Dashboard", "upcoming_epl_dashboard.py"),
}


def main():
    while True:
        os.system("cls" if os.name == "nt" else "clear")
        print("==========================================================")
        print("         SOCCER INTELLIGENCE & PREDICTION PIPELINE        ")
        print("==========================================================")
        print()
        print("  [1] UNIFIED    - Soccer Analytics Portal (Modern Flagship)")
        print("  [2] GOALS      - Goal & Scoreline Intelligence Dashboard")
        print("  [3] OUTCOMES   - Multi-League H/D/A Outcome Dashboard")
        print("  [4] BACKTEST   - EPL Residual Walk-Forward Dashboard")
        print("  [5] FIXTURES   - Upcoming EPL Single-League Dashboard")
        print("  [Q] EXIT       - Exit to Terminal")
        print()

        try:
            raw = input("Select dashboard [1-5 or Q]: ")
            choice = raw.replace("\r", "").strip().upper()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting.")
            break

        if not choice or choice in ("Q", "QUIT", "EXIT"):
            print("Exiting launcher. Goodbye!")
            break

        if choice not in DASHBOARDS:
            print("Invalid choice. Please choose 1-5 or Q.")
            input("Press Enter to continue...")
            continue

        name, script = DASHBOARDS[choice]
        script_path = ROOT / script
        if not script_path.exists():
            print(f"Error: Dashboard file not found at {script_path}")
            input("Press Enter to continue...")
            continue

        print(f"\nLaunching {name}...")
        print(f"Running: streamlit run {script}\n")
        try:
            subprocess.run([str(PYTHON), "-m", "streamlit", "run", str(script_path)])
        except KeyboardInterrupt:
            pass

        print("\nDashboard stopped.")
        input("Press Enter to return to menu...")


if __name__ == "__main__":
    main()
