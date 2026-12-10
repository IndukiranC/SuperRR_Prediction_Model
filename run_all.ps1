# Run all stages sequentially in PowerShell
$ErrorActionPreference = "Stop"
Set-Location "$PSScriptRoot\src"

Write-Host "Running Stage 1: Prepare..." -ForegroundColor Cyan
python 01_prepare.py

Write-Host "Running Stage 2: Win Probability & Next-Ball Model..." -ForegroundColor Cyan
python 02_win_probability.py

Write-Host "Running Stage 3: Pressure & Delivery Values (REI)..." -ForegroundColor Cyan
python 03_pressure_and_values.py

Write-Host "Running Stage 4: Joint Random-Effects Ratings & Posterior Sampling..." -ForegroundColor Cyan
python 04_ratings.py

Write-Host "Running Stage 5: Rankings, Reliability & Sensitivity Validation..." -ForegroundColor Cyan
python 05_rank_and_validate.py

Write-Host "Running Stage 6: Figures..." -ForegroundColor Cyan
python 06_figures.py

Write-Host "Exporting Reports (.docx & .pdf)..." -ForegroundColor Cyan
python export_report_docx.py

Write-Host "Building Glassmorphism Dashboard (dashboard.html)..." -ForegroundColor Cyan
python build_dashboard.py

Write-Host "Pipeline complete! Outputs in outputs/tables/, figures in outputs/figures/, reports and dashboard in root directory." -ForegroundColor Green
Set-Location "$PSScriptRoot"
