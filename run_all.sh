#!/usr/bin/env bash
set -euo pipefail

# Auto-detect python executable (python3 or python)
if command -v python3 &>/dev/null && ! python3 --version 2>&1 | grep -q "WindowsApps"; then
    PY="python3"
elif command -v python &>/dev/null; then
    PY="python"
else
    PY="python3"
fi

cd "$(dirname "$0")/src"
echo "Running Stage 1: Prepare..."
$PY 01_prepare.py
echo "Running Stage 2: Win Probability & Next-Ball Model..."
$PY 02_win_probability.py
echo "Running Stage 3: Pressure & Delivery Values (REI)..."
$PY 03_pressure_and_values.py
echo "Running Stage 4: Joint Random-Effects Ratings & Posterior Sampling..."
$PY 04_ratings.py
echo "Running Stage 5: Rankings, Reliability & Sensitivity Validation..."
$PY 05_rank_and_validate.py
echo "Running Stage 6: Figures..."
$PY 06_figures.py
echo "Exporting Reports (.docx & .pdf)..."
$PY export_report_docx.py
echo "Building Glassmorphism Dashboard (dashboard.html)..."
$PY build_dashboard.py
echo "Pipeline complete! All tables in outputs/tables/, figures in outputs/figures/, reports and dashboard in root directory."
