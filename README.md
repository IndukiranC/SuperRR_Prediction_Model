# SuperRR Prediction Model — Pressure Reliability Engine

**SupeRR Selector Season 2 (Round 1): Identifying the Most Reliable T20 Players Under Pressure**

A reproducible, opposition-adjusted, Bayesian shrinkage (BLUP) analytics system that measures how batters and bowlers perform in high-pressure T20 situations versus their own usual baseline, trained **strictly on the supplied IPL & T20I 2022–2026 data pack** (zero external data or reputation priors).

---

## Key Highlights & Findings

- **Data Scope**: **187,142** IPL + T20I deliveries across **814** valid matches (out of 883 total; 69 excluded for DLS, no-result, abandoned, ties, or <2 normal innings; super overs excluded).
- **Pressure Definition**: $\text{HIGH PRESSURE} = (\text{Leverage Index} \ge 1.5) \land (\text{Balls Remaining} \le 60)$, isolating **14,371** high-stakes deliveries (7.68% of play; 3.26x average leverage; 7.71% wicket rate vs 4.26% in ordinary play).
- **Performance Metric (REI)**: **Run-Equivalent Impact** converts win-probability shifts into leverage-neutral runs, pricing wickets dynamically by match state (median ~8.93 runs) while stripping fielding/bye noise and non-bowler run-outs.
- **Null Result on "Clutch Lift"**: Match-grouped cross-validation strictly prefers shrinking individual lift toward zero ($\lambda \ge 100,000$). Raw pressure averages have near-zero split-half repeatability ($r = -0.077$ batters, $+0.017$ bowlers), whereas shrunk ratings provide repeatable signal ($r = +0.234$ batters, $+0.415$ bowlers) and cut out-of-time batter MSE by **24.1%** vs league average.
- **Spin Dominance in the Endgame**: Mystery and elite leg-spinners (**Sunil Narine**, **Rashid Khan**, **Varun Chakravarthy**) lead all bowlers under pressure with sub-8.10 economies and 30%+ dot-ball rates.

---

## Official Top-10 Rankings

Players are ranked by **Pressure Reliability Rating (PRR)** — the 10th percentile of their posterior rating distribution ($\mu - 1.2816\sigma$), representing the impact level we are **90% confident** the player exceeds under pressure (runs added/saved per 100 pressure deliveries, opposition-adjusted).  
*Eligibility: $\ge 60$ pressure deliveries across $\ge 12$ pressure matches (37 batters, 46 bowlers).*

### Top 10 Batters Under Pressure

| Rank | Player | Team | PRR (10th %) | Rating (± SD) | Pressure SR | Balls (Matches) | $P(\text{Top 10})$ |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **1** | **Suryakumar Yadav** | Mumbai Indians | **+13.51** | +21.48 (±6.22) | 171.8 | 216 (21) | 97.5% |
| **2** | **Heinrich Klaasen** | Sunrisers Hyderabad | **+8.73** | +18.19 (±7.38) | 225.6 | 129 (19) | 89.3% |
| **3** | **Tim David** | Australia | **+7.36** | +17.05 (±7.56) | 187.6 | 217 (28) | 84.0% |
| **4** | **Namboori Tilak Varma** | India | **+5.99** | +14.09 (±6.32) | 153.2 | 312 (29) | 78.9% |
| **5** | **Shreyas Iyer** | India | **+5.51** | +14.39 (±6.93) | 203.0 | 167 (12) | 75.2% |
| **6** | **Andre Russell** | West Indies | **+2.48** | +13.42 (±8.54) | 177.0 | 100 (16) | 66.8% |
| **7** | **Nicholas Pooran** | Lucknow Super Giants | **−0.68** | +8.04 (±6.80) | 168.2 | 179 (17) | 43.3% |
| **8** | **Lokesh Rahul** | Delhi Capitals | **−2.13** | +6.61 (±6.82) | 149.6 | 123 (12) | 32.9% |
| **9** | **Dinesh Karthik** | Royal Challengers Bengaluru | **−3.83** | +7.36 (±8.73) | 201.8 | 114 (17) | 39.5% |
| **10** | **Shivam Dube** | India | **−4.23** | +5.04 (±7.23) | 135.2 | 162 (16) | 25.6% |

### Top 10 Bowlers Under Pressure

| Rank | Player | Team | PRR (10th %) | Rating (± SD) | Pressure Econ | Balls (Matches) | $P(\text{Top 10})$ |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **1** | **Sunil Narine** | Kolkata Knight Riders | **+6.20** | +14.19 (±6.23) | 6.83 | 115 (15) | 74.2% |
| **2** | **Rashid Khan** | Afghanistan | **+5.72** | +12.92 (±5.62) | 6.97 | 173 (20) | 70.9% |
| **3** | **Varun Chakravarthy** | India | **+5.59** | +13.13 (±5.88) | 8.03 | 148 (21) | 69.2% |
| **4** | **Kuldeep Yadav** | India | **+4.58** | +12.27 (±6.00) | 9.44 | 131 (14) | 63.9% |
| **5** | **Wanindu Hasaranga** | Sri Lanka | **+4.04** | +11.66 (±5.94) | 8.97 | 186 (23) | 61.6% |
| **6** | **Bhuvneshwar Kumar** | India | **+3.30** | +10.74 (±5.80) | 10.71 | 163 (21) | 56.2% |
| **7** | **Josh Hazlewood** | Royal Challengers Bengaluru | **+2.98** | +11.03 (±6.28) | 8.05 | 114 (21) | 55.4% |
| **8** | **Axar Patel** | India | **+2.37** | +9.65 (±5.68) | 8.09 | 141 (21) | 44.2% |
| **9** | **Haris Rauf** | Pakistan | **+0.57** | +8.97 (±6.55) | 9.74 | 114 (14) | 41.7% |
| **10** | **Jasprit Bumrah** | India | **+0.25** | +8.08 (±6.11) | 8.44 | 108 (16) | 39.0% |

---

## Pipeline Architecture

| Stage | Script | Purpose |
| :---: | :--- | :--- |
| **1** | `src/01_prepare.py` | Rebuilds team scores by estimating extras sizes (wide `1.15`, no-ball `0.97`, leg-bye `1.31`, bye `1.97`) from official margins; computes legal balls, target consistency, leave-one-match-out venue par, and chronological Elo. |
| **2** | `src/02_win_probability.py` | Trains out-of-fold (5-fold match-grouped) spline-logistic Win Probability models (Innings 1 & Chases) + 8-class next-ball outcome model; scores hypothetical next states. |
| **3** | `src/03_pressure_and_values.py` | Computes Leverage Index (`LI`), defines primary `HIGH PRESSURE` + 6 sensitivity variants, and calculates Run-Equivalent Impact (`REI`). |
| **4** | `src/04_ratings.py` | Solves the joint batter + bowler random-effects (BLUP) model with match-grouped CV penalty tuning and generates 1,500 posterior draws. |
| **5** | `src/05_rank_and_validate.py` | Produces PRR rankings, descriptive evidence tables, split-half reliability, out-of-time (<2025 vs 2025+) generalization, and 9-variant sensitivity overlap. |
| **6** | `src/06_figures.py` | Generates calibration, pressure-tier, forest, and shrinkage diagnostic plots (`outputs/figures/*.png`). |
| **—** | `src/export_report_docx.py` | Exports the formatted `METHODOLOGY.docx` (and `METHODOLOGY.pdf` via Word COM on Windows). |
| **—** | `src/build_dashboard.py` | Compiles all outputs and figures into the standalone Glassmorphism `dashboard.html`. |
| **—** | `src/tune_wp.py` | Grouped-CV benchmark showing spline-logistic regression beats boosted trees on ~800 matches. |

---

## Quick Start & Reproducibility

### 1. Install Dependencies
```bash
pip install -r requirements.txt
# Optional for DOCX export:
pip install python-docx
```

### 2. Run the Full Pipeline (Fixed Seed: 42)
- **Linux / macOS / Git Bash**:
  ```bash
  bash run_all.sh
  ```
- **Windows PowerShell**:
  ```powershell
  powershell -ExecutionPolicy Bypass -File run_all.ps1
  ```

### 3. Launch the Interactive Glassmorphism Dashboard
`dashboard.html` is a self-contained single-page application with search, sorting, filtering, and interactive player scorecard modals for all **815 batters** and **587 bowlers**:
```bash
python -m http.server 8080
# Open http://localhost:8080/dashboard.html in your browser
```

---

## Repository Structure

```text
├── data/
│   └── raw/                  # Supplied IPL & T20I 2022-26 CSVs
├── outputs/
│   ├── figures/              # Calibration, tier profile, forest & shrinkage plots
│   └── tables/               # Player tables, reliability, sensitivity & WP metrics
├── src/                      # Stage 01-06 pipeline, dashboard & report builders
├── dashboard.html            # Standalone Glassmorphism interactive dashboard
├── METHODOLOGY.md            # Full methodology & evidence report (Markdown)
├── METHODOLOGY.docx          # Formatted submission report (Word)
├── requirements.txt          # Pinned Python dependencies
├── run_all.sh                # End-to-end bash runner
└── run_all.ps1               # End-to-end PowerShell runner
```

---

## Scope Note
This dataset contains **no domestic (SMAT/state) cricket, no auction prices, and no retentions**. All ratings, baselines, and validations are derived strictly from the supplied IPL and T20I ball-by-ball records.
