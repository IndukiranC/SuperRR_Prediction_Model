"""
Build the standalone Glassmorphism Dashboard for the Pressure Reliability Engine.
Compiles all data from outputs/tables/, embeds base64 figures, and generates
a sleek, client-ready interactive application: dashboard.html
"""
import base64
import json
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "outputs" / "tables"
FIGS = ROOT / "outputs" / "figures"
OUT_HTML = ROOT / "dashboard.html"

# 1. Load Tables & Clean NaNs for JSON Serialization
pb = pd.read_csv(TABLES / "player_table_batters.csv")
pw = pd.read_csv(TABLES / "player_table_bowlers.csv")
tiers = pd.read_csv(TABLES / "pressure_tier_profile.csv")
r_split = pd.read_csv(TABLES / "reliability_split_half.csv")
r_oot = pd.read_csv(TABLES / "reliability_out_of_time.csv")
sens = pd.read_csv(TABLES / "sensitivity_top10_overlap.csv")
extras_info = json.load(open(TABLES / "extras_model.json"))
model_params = json.load(open(TABLES / "rating_model_params.json"))

def clean_df(df):
    d = df.copy()
    for col in d.columns:
        if d[col].dtype == float:
            d[col] = d[col].replace([np.inf, -np.inf], np.nan).fillna(0).round(3)
        elif d[col].dtype == int:
            d[col] = d[col].fillna(0)
        else:
            d[col] = d[col].fillna("")
    return d

pb_clean = clean_df(pb)
pw_clean = clean_df(pw)
tiers_clean = clean_df(tiers)
r_split_clean = clean_df(r_split)
r_oot_clean = clean_df(r_oot)
sens_clean = clean_df(sens)

# 2. Encode Figures to Base64
figures_b64 = {}
for fig_file in FIGS.glob("*.png"):
    with open(fig_file, "rb") as f:
        figures_b64[fig_file.stem] = "data:image/png;base64," + base64.b64encode(f.read()).decode("utf-8")

# 3. Construct Complete Client-Side Dataset
client_data = {
    "batters": pb_clean.to_dict(orient="records"),
    "bowlers": pw_clean.to_dict(orient="records"),
    "tiers": tiers_clean.to_dict(orient="records"),
    "split_half": r_split_clean.to_dict(orient="records"),
    "out_of_time": r_oot_clean.to_dict(orient="records"),
    "sensitivity": sens_clean.to_dict(orient="records"),
    "extras": extras_info,
    "model_params": model_params,
    "figures": figures_b64
}

client_data_json = json.dumps(client_data)

# 4. Generate the Glassmorphism HTML
html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Pressure Reliability Engine | T20 Analytics Dashboard</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap" rel="stylesheet">
  <style>
    :root {{
      --bg-dark: #0a0d18;
      --card-bg: rgba(18, 24, 44, 0.65);
      --card-border: rgba(255, 255, 255, 0.08);
      --card-hover: rgba(26, 34, 62, 0.85);
      --accent-cyan: #38bdf8;
      --accent-amber: #fbbf24;
      --accent-emerald: #34d399;
      --accent-rose: #f43f5e;
      --accent-purple: #a855f7;
      --text-main: #f1f5f9;
      --text-muted: #94a3b8;
      --glass-shadow: 0 12px 40px 0 rgba(0, 0, 0, 0.45);
    }}

    * {{
      box-sizing: border-box;
      margin: 0;
      padding: 0;
    }}

    body {{
      font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
      background-color: var(--bg-dark);
      color: var(--text-main);
      min-height: 100vh;
      overflow-x: hidden;
      line-height: 1.5;
      background-image: 
        radial-gradient(at 0% 0%, rgba(56, 189, 248, 0.12) 0px, transparent 50%),
        radial-gradient(at 100% 0%, rgba(168, 85, 247, 0.12) 0px, transparent 50%),
        radial-gradient(at 50% 100%, rgba(251, 191, 36, 0.08) 0px, transparent 50%);
      background-attachment: fixed;
    }}

    /* Glass Containers */
    .glass {{
      background: var(--card-bg);
      backdrop-filter: blur(20px);
      -webkit-backdrop-filter: blur(20px);
      border: 1px solid var(--card-border);
      box-shadow: var(--glass-shadow);
      border-radius: 16px;
    }}

    .glass-card {{
      background: rgba(255, 255, 255, 0.03);
      backdrop-filter: blur(16px);
      -webkit-backdrop-filter: blur(16px);
      border: 1px solid rgba(255, 255, 255, 0.07);
      border-radius: 14px;
      transition: all 0.25s ease;
    }}

    .glass-card:hover {{
      background: rgba(255, 255, 255, 0.05);
      border-color: rgba(255, 255, 255, 0.15);
      transform: translateY(-2px);
      box-shadow: 0 8px 30px rgba(0, 0, 0, 0.35);
    }}

    /* Container & Header */
    .dashboard-container {{
      max-width: 1440px;
      margin: 0 auto;
      padding: 24px 32px 80px 32px;
    }}

    header {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      padding: 24px 32px;
      margin-bottom: 24px;
      position: relative;
      overflow: hidden;
    }}

    header::after {{
      content: '';
      position: absolute;
      top: 0;
      left: 0;
      right: 0;
      height: 2px;
      background: linear-gradient(90deg, #38bdf8, #a855f7, #fbbf24);
    }}

    .logo-area h1 {{
      font-size: 26px;
      font-weight: 800;
      letter-spacing: -0.5px;
      background: linear-gradient(135deg, #ffffff 30%, #94a3b8 100%);
      -webkit-background-clip: text;
      -webkit-text-fill-color: transparent;
    }}

    .logo-area p {{
      font-size: 13px;
      color: var(--accent-cyan);
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 1px;
    }}

    .header-badges {{
      display: flex;
      gap: 12px;
    }}

    .badge {{
      display: inline-flex;
      align-items: center;
      padding: 6px 14px;
      border-radius: 9999px;
      font-size: 12px;
      font-weight: 600;
      background: rgba(255, 255, 255, 0.05);
      border: 1px solid rgba(255, 255, 255, 0.1);
    }}

    .badge.cyan {{ color: var(--accent-cyan); border-color: rgba(56, 189, 248, 0.3); background: rgba(56, 189, 248, 0.08); }}
    .badge.gold {{ color: var(--accent-amber); border-color: rgba(251, 191, 36, 0.3); background: rgba(251, 191, 36, 0.08); }}
    .badge.green {{ color: var(--accent-emerald); border-color: rgba(52, 211, 153, 0.3); background: rgba(52, 211, 153, 0.08); }}
    .badge.purple {{ color: var(--accent-purple); border-color: rgba(168, 85, 247, 0.3); background: rgba(168, 85, 247, 0.08); }}

    /* Quick Stat Bar */
    .stat-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
      gap: 16px;
      margin-bottom: 24px;
    }}

    .stat-box {{
      padding: 18px 20px;
    }}

    .stat-label {{
      font-size: 12px;
      font-weight: 600;
      color: var(--text-muted);
      text-transform: uppercase;
      letter-spacing: 0.5px;
      margin-bottom: 4px;
    }}

    .stat-value {{
      font-size: 26px;
      font-weight: 800;
      font-family: 'JetBrains Mono', monospace;
      color: #fff;
    }}

    .stat-sub {{
      font-size: 11.5px;
      color: var(--accent-cyan);
      margin-top: 4px;
      font-weight: 500;
    }}

    /* Navigation Tabs */
    .tab-bar {{
      display: flex;
      gap: 8px;
      padding: 8px;
      margin-bottom: 24px;
      overflow-x: auto;
    }}

    .tab-btn {{
      padding: 10px 20px;
      border-radius: 10px;
      font-size: 13.5px;
      font-weight: 600;
      color: var(--text-muted);
      background: transparent;
      border: 1px solid transparent;
      cursor: pointer;
      transition: all 0.2s ease;
      display: flex;
      align-items: center;
      gap: 8px;
      white-space: nowrap;
    }}

    .tab-btn:hover {{
      color: #fff;
      background: rgba(255, 255, 255, 0.04);
    }}

    .tab-btn.active {{
      color: #fff;
      background: rgba(56, 189, 248, 0.15);
      border-color: rgba(56, 189, 248, 0.4);
      box-shadow: 0 0 20px rgba(56, 189, 248, 0.2);
    }}

    /* Content Panels */
    .tab-pane {{
      display: none;
    }}

    .tab-pane.active {{
      display: block;
      animation: fadeIn 0.3s ease;
    }}

    @keyframes fadeIn {{
      from {{ opacity: 0; transform: translateY(6px); }}
      to {{ opacity: 1; transform: translateY(0); }}
    }}

    /* Key Insights Grid */
    .insights-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(320px, 1fr));
      gap: 20px;
      margin-bottom: 24px;
    }}

    .insight-card {{
      padding: 22px;
    }}

    .insight-card h3 {{
      font-size: 16px;
      font-weight: 700;
      margin-bottom: 10px;
      display: flex;
      align-items: center;
      gap: 8px;
    }}

    .insight-card p {{
      font-size: 13.5px;
      color: #cbd5e1;
      line-height: 1.6;
    }}

    /* Tables & Controls */
    .table-controls {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 16px;
      padding: 20px 24px;
      border-bottom: 1px solid var(--card-border);
    }}

    .search-input {{
      padding: 10px 16px;
      background: rgba(0, 0, 0, 0.25);
      border: 1px solid rgba(255, 255, 255, 0.12);
      border-radius: 10px;
      color: #fff;
      font-size: 13.5px;
      width: 280px;
      outline: none;
      transition: all 0.2s ease;
    }}

    .search-input:focus {{
      border-color: var(--accent-cyan);
      box-shadow: 0 0 12px rgba(56, 189, 248, 0.25);
    }}

    .filter-group {{
      display: flex;
      gap: 12px;
      align-items: center;
    }}

    .select-dropdown {{
      padding: 9px 14px;
      background: rgba(18, 24, 44, 0.9);
      border: 1px solid rgba(255, 255, 255, 0.12);
      border-radius: 10px;
      color: #fff;
      font-size: 13px;
      outline: none;
      cursor: pointer;
    }}

    .table-container {{
      overflow-x: auto;
      max-height: 650px;
    }}

    table {{
      width: 100%;
      border-collapse: collapse;
      text-align: left;
      font-size: 13px;
    }}

    th {{
      padding: 14px 18px;
      background: rgba(10, 14, 28, 0.95);
      color: var(--text-muted);
      font-weight: 600;
      text-transform: uppercase;
      font-size: 11px;
      letter-spacing: 0.5px;
      position: sticky;
      top: 0;
      z-index: 10;
      cursor: pointer;
      user-select: none;
    }}

    th:hover {{
      color: #fff;
    }}

    td {{
      padding: 14px 18px;
      border-bottom: 1px solid rgba(255, 255, 255, 0.04);
      color: #cbd5e1;
    }}

    tr:hover td {{
      background: rgba(255, 255, 255, 0.03);
      color: #fff;
      cursor: pointer;
    }}

    .rank-cell {{
      font-family: 'JetBrains Mono', monospace;
      font-weight: 700;
      color: var(--accent-amber);
    }}

    .player-name {{
      font-weight: 700;
      color: #fff;
    }}

    .team-tag {{
      font-size: 11px;
      color: var(--text-muted);
    }}

    .num {{
      font-family: 'JetBrains Mono', monospace;
      font-size: 12.5px;
    }}

    .positive {{ color: var(--accent-emerald); font-weight: 600; }}
    .negative {{ color: var(--accent-rose); font-weight: 600; }}

    /* Modal / Detail Popup */
    .modal-overlay {{
      display: none;
      position: fixed;
      top: 0;
      left: 0;
      right: 0;
      bottom: 0;
      background: rgba(0, 0, 0, 0.75);
      backdrop-filter: blur(12px);
      z-index: 999;
      justify-content: center;
      align-items: center;
      padding: 24px;
    }}

    .modal-overlay.active {{
      display: flex;
    }}

    .modal-content {{
      width: 100%;
      max-width: 680px;
      background: rgba(18, 24, 46, 0.95);
      border: 1px solid rgba(255, 255, 255, 0.15);
      border-radius: 20px;
      padding: 32px;
      box-shadow: 0 25px 60px rgba(0, 0, 0, 0.6);
      position: relative;
    }}

    .close-btn {{
      position: absolute;
      top: 20px;
      right: 20px;
      background: rgba(255, 255, 255, 0.08);
      border: none;
      color: #fff;
      width: 32px;
      height: 32px;
      border-radius: 50%;
      cursor: pointer;
      font-size: 16px;
      display: flex;
      align-items: center;
      justify-content: center;
    }}

    .close-btn:hover {{
      background: rgba(255, 255, 255, 0.15);
    }}

    /* Figures Grid */
    .figures-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(480px, 1fr));
      gap: 24px;
      margin-top: 24px;
    }}

    .figure-card {{
      padding: 20px;
    }}

    .figure-card h4 {{
      font-size: 14.5px;
      font-weight: 700;
      margin-bottom: 14px;
      color: var(--accent-cyan);
    }}

    .figure-card img {{
      width: 100%;
      border-radius: 10px;
      border: 1px solid rgba(255, 255, 255, 0.06);
    }}

    /* Pagination */
    .pagination {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      padding: 16px 24px;
      border-top: 1px solid var(--card-border);
      font-size: 12.5px;
      color: var(--text-muted);
    }}

    .page-btn {{
      padding: 6px 14px;
      background: rgba(255, 255, 255, 0.05);
      border: 1px solid rgba(255, 255, 255, 0.1);
      color: #fff;
      border-radius: 8px;
      cursor: pointer;
    }}

    .page-btn:disabled {{
      opacity: 0.3;
      cursor: not-allowed;
    }}

    /* Responsive */
    @media (max-width: 768px) {{
      .dashboard-container {{ padding: 12px; }}
      header {{ flex-direction: column; gap: 16px; align-items: flex-start; }}
      .figures-grid {{ grid-template-columns: 1fr; }}
      .search-input {{ width: 100%; }}
      .table-controls {{ flex-direction: column; align-items: stretch; }}
    }}
  </style>
</head>
<body>

  <div class="dashboard-container">
    
    <!-- Top Header -->
    <header class="glass">
      <div class="logo-area">
        <h1>PRESSURE RELIABILITY ENGINE</h1>
        <p>SupeRR Selector S2 — T20 Pressure Analytics & Reliability Intelligence</p>
      </div>
      <div class="header-badges">
        <span class="badge cyan">IPL 2022–26 & T20I</span>
        <span class="badge gold">BLUP Mixed-Model</span>
        <span class="badge green">Strict Out-of-Fold</span>
      </div>
    </header>

    <!-- Quick Metrics Row -->
    <div class="stat-grid">
      <div class="glass stat-box">
        <div class="stat-label">Total Deliveries</div>
        <div class="stat-value">187,142</div>
        <div class="stat-sub">Across 814 Valid Matches</div>
      </div>
      <div class="glass stat-box">
        <div class="stat-label">High-Pressure Balls</div>
        <div class="stat-value" style="color: var(--accent-amber);">14,371</div>
        <div class="stat-sub">7.68% Total Ball Share</div>
      </div>
      <div class="glass stat-box">
        <div class="stat-label">Top Ranked Batter</div>
        <div class="stat-value" style="color: var(--accent-cyan); font-size: 20px; white-space: nowrap;">Suryakumar Yadav</div>
        <div class="stat-sub">PRR +13.51 (97.5% in Top-10)</div>
      </div>
      <div class="glass stat-box">
        <div class="stat-label">Top Ranked Bowler</div>
        <div class="stat-value" style="color: var(--accent-purple); font-size: 20px; white-space: nowrap;">Sunil Narine</div>
        <div class="stat-sub">PRR +6.20 runs saved (74.2% Top-10)</div>
      </div>
      <div class="glass stat-box">
        <div class="stat-label">Eligible Cohort</div>
        <div class="stat-value">83 Players</div>
        <div class="stat-sub">37 Batters & 46 Bowlers</div>
      </div>
    </div>

    <!-- Navigation Tabs -->
    <nav class="glass tab-bar">
      <button class="tab-btn active" onclick="switchTab('insights')">
        <svg width="16" height="16" fill="currentColor" viewBox="0 0 16 16"><path d="M8 15A7 7 0 1 1 8 1a7 7 0 0 1 0 14zm0 1A8 8 0 1 0 8 0a8 8 0 0 0 0 16z"/><path d="m8.93 6.588-2.29.287-.082.38.45.083c.294.07.352.176.288.469l-.738 3.468c-.194.897.105 1.319.808 1.319.545 0 1.178-.252 1.465-.598l.088-.416c-.2.176-.492.246-.686.246-.275 0-.375-.193-.304-.533L8.93 6.588zM9 4.5a1 1 0 1 1-2 0 1 1 0 0 1 2 0z"/></svg>
        Executive Insights & Tiers
      </button>
      <button class="tab-btn" onclick="switchTab('batters')">
        <svg width="16" height="16" fill="currentColor" viewBox="0 0 16 16"><path d="M5.5 13a3.5 3.5 0 0 1-3.5-3.5V2.5A2.5 2.5 0 0 1 4.5 0h7A2.5 2.5 0 0 1 14 2.5v7a3.5 3.5 0 0 1-3.5 3.5h-5z"/></svg>
        Batters Intelligence (Browse All 815)
      </button>
      <button class="tab-btn" onclick="switchTab('bowlers')">
        <svg width="16" height="16" fill="currentColor" viewBox="0 0 16 16"><path d="M8 1a7 7 0 1 0 0 14A7 7 0 0 0 8 1zm0 1a6 6 0 1 1 0 12A6 6 0 0 1 8 2z"/></svg>
        Bowlers Intelligence (Browse All 587)
      </button>
      <button class="tab-btn" onclick="switchTab('reliability')">
        <svg width="16" height="16" fill="currentColor" viewBox="0 0 16 16"><path d="M2.5 1A1.5 1.5 0 0 0 1 2.5v11A1.5 1.5 0 0 0 2.5 15h11a1.5 1.5 0 0 0 1.5-1.5v-11A1.5 1.5 0 0 0 13.5 1h-11zM2 2.5a.5.5 0 0 1 .5-.5h11a.5.5 0 0 1 .5.5v11a.5.5 0 0 1-.5.5h-11a.5.5 0 0 1-.5-.5v-11z"/></svg>
        Validation & Reliability Matrix
      </button>
      <button class="tab-btn" onclick="switchTab('methodology')">
        <svg width="16" height="16" fill="currentColor" viewBox="0 0 16 16"><path d="M14 1a1 1 0 0 1 1 1v12a1 1 0 0 1-1 1H2a1 1 0 0 1-1-1V2a1 1 0 0 1 1-1h12zM2 0a2 2 0 0 0-2 2v12a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V2a2 2 0 0 0-2-2H2z"/></svg>
        Formulas & Architecture
      </button>
    </nav>

    <!-- Tab 1: Executive Insights -->
    <div id="pane-insights" class="tab-pane active">
      
      <div class="insights-grid">
        <div class="glass-card insight-card">
          <h3 style="color: var(--accent-amber);">
            <svg width="18" height="18" fill="currentColor" viewBox="0 0 16 16"><path d="M11.251.068a.5.5 0 0 1 .227.58L9.677 6.5H13a.5.5 0 0 1 .364.843l-8 8.5a.5.5 0 0 1-.842-.49L6.323 9.5H3a.5.5 0 0 1-.364-.843l8-8.5a.5.5 0 0 1 .615-.09z"/></svg>
            1. The Acute Pressure Shift
          </h3>
          <p>
            High Pressure is not just death overs; it is <strong>volatility compression</strong>. In the HIGH pressure tier, average leverage is <strong>3.26x</strong>, matches are dead-even (|WP-0.5| = 0.20), and wicket rates surge to <strong>7.71% per ball</strong> (an 81% relative increase over ordinary play). Dot balls drop from 37% to 24% as batters are forced to hit.
          </p>
        </div>

        <div class="glass-card insight-card">
          <h3 style="color: var(--accent-purple);">
            <svg width="18" height="18" fill="currentColor" viewBox="0 0 16 16"><path d="M8 15A7 7 0 1 1 8 1a7 7 0 0 1 0 14zm0 1A8 8 0 1 0 8 0a8 8 0 0 0 0 16z"/></svg>
            2. Spin Dominance in the Endgame
          </h3>
          <p>
            Conventional cricket wisdom reserves death overs exclusively for fast yorker bowlers. However, empirical mixed-model ratings show that <strong>mystery and elite leg-spinners (Sunil Narine #1, Rashid Khan #2, Varun Chakravarthy #3)</strong> hold the lowest economy rates under pressure (Narine 6.83, Rashid 6.97) while sustaining 30%+ dot ball rates.
          </p>
        </div>

        <div class="glass-card insight-card">
          <h3 style="color: var(--accent-cyan);">
            <svg width="18" height="18" fill="currentColor" viewBox="0 0 16 16"><path d="M13.5 3a.5.5 0 0 1 .5.5V11a.5.5 0 0 1-.5.5H13v2.5a.5.5 0 0 1-.854.354L9.293 11.5H2.5A1.5 1.5 0 0 1 1 10V3.5a.5.5 0 0 1 .5-.5h12z"/></svg>
            3. The "Clutch Lift" Null Result
          </h3>
          <p>
            Cross-validation across 800 matches strictly preferred zero player-specific lift (lambda >= 100,000). There is <strong>no statistical evidence for a separate 'clutch gene'</strong>. What fans label as clutch performance is an elite player executing their high general baseline skill under extreme stakes.
          </p>
        </div>
      </div>

      <!-- Pressure Tiers Profile Table -->
      <div class="glass" style="margin-bottom: 24px;">
        <div style="padding: 20px 24px; border-bottom: 1px solid var(--card-border);">
          <h3 style="font-size: 16px; font-weight: 700;">Empirical Pressure Tiers Profile (All 187k Deliveries)</h3>
          <p style="font-size: 12.5px; color: var(--text-muted);">How high-pressure situations cleanly separate from ordinary play across game-state signals.</p>
        </div>
        <div class="table-container">
          <table id="tiers-table">
            <thead>
              <tr>
                <th>Pressure Tier</th>
                <th>Deliveries</th>
                <th>Share %</th>
                <th>Mean LI</th>
                <th>Avg Balls Left</th>
                <th>Avg Wkts Down</th>
                <th>Req Run Rate</th>
                <th>Strike Rate</th>
                <th>Dot %</th>
                <th>Wicket %</th>
                <th>Mean |WPA|</th>
              </tr>
            </thead>
            <tbody id="tiers-body">
              <!-- Dynamically populated -->
            </tbody>
          </table>
        </div>
      </div>

      <!-- Figures Visual Grid -->
      <div class="figures-grid">
        <div class="glass figure-card">
          <h4>Figure 1: Win Probability Model Calibration</h4>
          <img src="{figures_b64.get('fig1_wp_calibration', '')}" alt="WP Calibration">
        </div>
        <div class="glass figure-card">
          <h4>Figure 2: Empirical Metric Shifts Across Pressure Tiers</h4>
          <img src="{figures_b64.get('fig2_pressure_tiers', '')}" alt="Pressure Tiers">
        </div>
      </div>

    </div>

    <!-- Tab 2: Batters Explorer -->
    <div id="pane-batters" class="tab-pane">
      <div class="glass">
        <div class="table-controls">
          <div>
            <h3 style="font-size: 16px; font-weight: 700;">Batters Pressure Ratings & Intelligence</h3>
            <p style="font-size: 12px; color: var(--text-muted);">Sorted by Pressure Reliability Rating (PRR = 10th Percentile of Posterior: runs added / 100 balls).</p>
          </div>
          <div class="filter-group">
            <input type="text" id="batter-search" class="search-input" placeholder="Search batter or team..." oninput="filterBatters()">
            <select id="batter-eligibility" class="select-dropdown" onchange="filterBatters()">
              <option value="eligible">Eligible Contenders (>=60 balls, >=12 matches)</option>
              <option value="all">All Batters (815 Players)</option>
            </select>
          </div>
        </div>

        <div class="table-container">
          <table>
            <thead>
              <tr>
                <th onclick="sortBatters('rank')">Rank ⬍</th>
                <th onclick="sortBatters('player')">Player ⬍</th>
                <th onclick="sortBatters('team')">Team ⬍</th>
                <th onclick="sortBatters('PRR_10th_pct')">PRR (10th %) ⬍</th>
                <th onclick="sortBatters('pressure_rating')">Rating (SD) ⬍</th>
                <th onclick="sortBatters('pressure_SR')">Pressure SR ⬍</th>
                <th onclick="sortBatters('usual_SR')">Usual SR ⬍</th>
                <th onclick="sortBatters('pressure_balls')">Balls (Matches) ⬍</th>
                <th onclick="sortBatters('pressure_balls_per_dismissal')">Balls/Dism ⬍</th>
                <th onclick="sortBatters('pressure_dot_pct')">Dot % ⬍</th>
                <th onclick="sortBatters('pct_appearances_above_expectation')">Apps > Exp ⬍</th>
                <th onclick="sortBatters('P_top10')">P(Top 10) ⬍</th>
              </tr>
            </thead>
            <tbody id="batters-body">
              <!-- Dynamically populated -->
            </tbody>
          </table>
        </div>

        <div class="pagination">
          <span id="batter-page-info">Showing 1-15</span>
          <div style="display: flex; gap: 8px;">
            <button class="page-btn" id="b-prev" onclick="changeBatterPage(-1)">Previous</button>
            <button class="page-btn" id="b-next" onclick="changeBatterPage(1)">Next</button>
          </div>
        </div>
      </div>

      <div class="figures-grid">
        <div class="glass figure-card">
          <h4>Figure 3: Top 10 Batters Forest Plot with 80% Uncertainty Intervals</h4>
          <img src="{figures_b64.get('fig3_top10_batters', '')}" alt="Top 10 Batters">
        </div>
        <div class="glass figure-card">
          <h4>Figure 4: Empirical Bayes Shrinkage Effect (Batters)</h4>
          <img src="{figures_b64.get('fig4_shrinkage_batters', '')}" alt="Shrinkage Batters">
        </div>
      </div>
    </div>

    <!-- Tab 3: Bowlers Explorer -->
    <div id="pane-bowlers" class="tab-pane">
      <div class="glass">
        <div class="table-controls">
          <div>
            <h3 style="font-size: 16px; font-weight: 700;">Bowlers Pressure Ratings & Intelligence</h3>
            <p style="font-size: 12px; color: var(--text-muted);">Sorted by Pressure Reliability Rating (PRR = 10th Percentile of Posterior: runs saved / 100 balls).</p>
          </div>
          <div class="filter-group">
            <input type="text" id="bowler-search" class="search-input" placeholder="Search bowler or team..." oninput="filterBowlers()">
            <select id="bowler-eligibility" class="select-dropdown" onchange="filterBowlers()">
              <option value="eligible">Eligible Contenders (>=60 balls, >=12 matches)</option>
              <option value="all">All Bowlers (587 Players)</option>
            </select>
          </div>
        </div>

        <div class="table-container">
          <table>
            <thead>
              <tr>
                <th onclick="sortBowlers('rank')">Rank ⬍</th>
                <th onclick="sortBowlers('player')">Player ⬍</th>
                <th onclick="sortBowlers('team')">Team ⬍</th>
                <th onclick="sortBowlers('PRR_10th_pct')">PRR (10th %) ⬍</th>
                <th onclick="sortBowlers('pressure_rating')">Rating (SD) ⬍</th>
                <th onclick="sortBowlers('pressure_economy')">Pressure Econ ⬍</th>
                <th onclick="sortBowlers('usual_economy')">Usual Econ ⬍</th>
                <th onclick="sortBowlers('pressure_balls')">Balls (Matches) ⬍</th>
                <th onclick="sortBowlers('pressure_balls_per_wicket')">Balls/Wkt ⬍</th>
                <th onclick="sortBowlers('pressure_dot_pct')">Dot % ⬍</th>
                <th onclick="sortBowlers('pct_appearances_above_expectation')">Apps > Exp ⬍</th>
                <th onclick="sortBowlers('P_top10')">P(Top 10) ⬍</th>
              </tr>
            </thead>
            <tbody id="bowlers-body">
              <!-- Dynamically populated -->
            </tbody>
          </table>
        </div>

        <div class="pagination">
          <span id="bowler-page-info">Showing 1-15</span>
          <div style="display: flex; gap: 8px;">
            <button class="page-btn" id="w-prev" onclick="changeBowlerPage(-1)">Previous</button>
            <button class="page-btn" id="w-next" onclick="changeBowlerPage(1)">Next</button>
          </div>
        </div>
      </div>

      <div class="figures-grid">
        <div class="glass figure-card">
          <h4>Figure 5: Top 10 Bowlers Forest Plot with 80% Uncertainty Intervals</h4>
          <img src="{figures_b64.get('fig3_top10_bowlers', '')}" alt="Top 10 Bowlers">
        </div>
        <div class="glass figure-card">
          <h4>Figure 6: Empirical Bayes Shrinkage Effect (Bowlers)</h4>
          <img src="{figures_b64.get('fig4_shrinkage_bowlers', '')}" alt="Shrinkage Bowlers">
        </div>
      </div>
    </div>

    <!-- Tab 4: Validation & Reliability -->
    <div id="pane-reliability" class="tab-pane">
      <div class="insights-grid">
        <div class="glass-card insight-card">
          <h3 style="color: var(--accent-cyan);">Split-Half Repeatability Matrix</h3>
          <p style="margin-bottom: 12px;">Evaluating disjoint random match halves (N>=20 balls each half):</p>
          <table style="font-size: 12px;">
            <thead>
              <tr><th>Metric</th><th>Batters (n=62)</th><th>Bowlers (n=78)</th></tr>
            </thead>
            <tbody>
              <tr><td><strong>Shrunk Rating (P_i)</strong></td><td class="positive">+0.234</td><td class="positive">+0.415</td></tr>
              <tr><td>Usual Level (b, w)</td><td class="positive">+0.242</td><td class="positive">+0.447</td></tr>
              <tr><td>Raw Pressure Mean</td><td class="negative">-0.077 (Noise)</td><td style="color: var(--text-muted);">+0.017 (Noise)</td></tr>
              <tr><td>Lift (c, d)</td><td class="negative">-0.133</td><td class="negative">-0.014</td></tr>
            </tbody>
          </table>
        </div>

        <div class="glass-card insight-card">
          <h3 style="color: var(--accent-emerald);">Out-of-Time Prediction (Train &lt;2025, Predict 2025+)</h3>
          <p style="margin-bottom: 12px;">MSE on unseen future matches (lower is better):</p>
          <table style="font-size: 12px;">
            <thead>
              <tr><th>Model / Benchmark</th><th>Batters (n=38)</th><th>Bowlers (n=48)</th></tr>
            </thead>
            <tbody>
              <tr><td><strong>Model Pressure Rating</strong></td><td class="positive"><strong>0.1914</strong></td><td>0.3008</td></tr>
              <tr><td>League Average Baseline</td><td>0.2523</td><td>0.2976</td></tr>
              <tr><td>Raw All Deliveries Mean</td><td>0.2237</td><td>0.2914</td></tr>
              <tr><td>Raw Past Pressure Mean</td><td class="negative">0.4211 (Overfit)</td><td class="negative">0.4858 (Overfit)</td></tr>
            </tbody>
          </table>
        </div>
      </div>

      <!-- Sensitivity Overlap Table -->
      <div class="glass" style="margin-top: 24px;">
        <div style="padding: 20px 24px; border-bottom: 1px solid var(--card-border);">
          <h3 style="font-size: 16px; font-weight: 700;">Top-10 Robustness Across 9 Sensitivity Perturbations</h3>
          <p style="font-size: 12.5px; color: var(--text-muted);">Verifying how many of the primary top 10 survive across model-free, phase, and shrinkage variants.</p>
        </div>
        <div class="table-container">
          <table>
            <thead>
              <tr><th>Variant Description</th><th>Pressure Balls</th><th>Batters Overlap</th><th>Bowlers Overlap</th></tr>
            </thead>
            <tbody id="sensitivity-body">
              <!-- Dynamically populated -->
            </tbody>
          </table>
        </div>
      </div>
    </div>

    <!-- Tab 5: Methodology & Formulas -->
    <div id="pane-methodology" class="tab-pane">
      <div class="glass" style="padding: 32px;">
        <h2 style="font-size: 20px; font-weight: 800; margin-bottom: 16px; color: var(--accent-cyan);">Architecture & Formulation Guide</h2>
        <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 24px;">
          <div>
            <h4 style="color: var(--accent-amber); margin-bottom: 8px;">1. Leverage Index (LI)</h4>
            <p style="font-size: 13.5px; color: #cbd5e1;">LI = Expected |delta WP| / 0.0129. Evaluates all 8 possible next-ball outcomes dynamically using out-of-fold spline-logistic win probability models.</p>
          </div>
          <div>
            <h4 style="color: var(--accent-purple); margin-bottom: 8px;">2. Run-Equivalent Impact (REI)</h4>
            <p style="font-size: 13.5px; color: #cbd5e1;">REI = (WP_effective - WP_pre) / max(rho, 0.0015). Converts win equity swings into leverage-neutral runs. Dynamic state-priced wickets (median 8.93 runs).</p>
          </div>
          <div>
            <h4 style="color: var(--accent-emerald); margin-bottom: 8px;">3. Joint Random-Effects BLUP</h4>
            <p style="font-size: 13.5px; color: #cbd5e1;">REI = fixed_effects + (b_i + c_i*H) - (w_j + d_j*H) + e. Simultaneously adjusts for opposition quality and bridges IPL with T20I.</p>
          </div>
          <div>
            <h4 style="color: var(--accent-rose); margin-bottom: 8px;">4. PRR Ranking Score</h4>
            <p style="font-size: 13.5px; color: #cbd5e1;">PRR = Posterior Mean - 1.2816 * Posterior SD. Rewards both level and uncertainty: "90% confident true ability exceeds PRR".</p>
          </div>
        </div>
      </div>
    </div>

  </div>

  <!-- Player Detail Modal -->
  <div id="player-modal" class="modal-overlay" onclick="closeModal(event)">
    <div class="modal-content glass" onclick="event.stopPropagation()">
      <button class="close-btn" onclick="closeModal()">&times;</button>
      <div id="modal-body">
        <!-- Dynamically injected -->
      </div>
    </div>
  </div>

  <!-- Client-Side App Logic -->
  <script>
    const DATA = {client_data_json};

    let curBatters = [...DATA.batters];
    let curBowlers = [...DATA.bowlers];
    let bPage = 1, wPage = 1;
    const PAGE_SIZE = 15;
    let bSortCol = 'rank', bSortAsc = true;
    let wSortCol = 'rank', wSortAsc = true;

    // Tab Switching
    function switchTab(tabId) {{
      document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
      document.querySelectorAll('.tab-pane').forEach(p => p.classList.remove('active'));
      document.getElementById('pane-' + tabId).classList.add('active');
      event.currentTarget.classList.add('active');
    }}

    // Populate Pressure Tiers
    function renderTiers() {{
      const tbody = document.getElementById('tiers-body');
      tbody.innerHTML = DATA.tiers.map(r => `
        <tr>
          <td style="font-weight: 700; color: ${{r.tier === 'HIGH pressure' ? 'var(--accent-amber)' : '#fff'}};">${{r.tier}}</td>
          <td class="num">${{Number(r.deliveries).toLocaleString()}}</td>
          <td class="num">${{r['share_%']}}%</td>
          <td class="num" style="color: var(--accent-cyan); font-weight: 700;">${{r.mean_LI}}</td>
          <td class="num">${{r.avg_balls_left}}</td>
          <td class="num">${{r.avg_wkts_down}}</td>
          <td class="num">${{r.avg_req_rate || '—'}}</td>
          <td class="num">${{r.strike_rate}}</td>
          <td class="num">${{r['dot_%']}}%</td>
          <td class="num" style="color: var(--accent-rose);">${{r['wicket_%']}}%</td>
          <td class="num">${{r['mean_|WPA|/ball']}}</td>
        </tr>
      `).join('');
    }}

    // Batters Filtering & Sorting
    function filterBatters() {{
      const q = document.getElementById('batter-search').value.toLowerCase();
      const elig = document.getElementById('batter-eligibility').value;
      curBatters = DATA.batters.filter(b => {{
        const matchQ = b.player.toLowerCase().includes(q) || b.team.toLowerCase().includes(q);
        const matchElig = (elig === 'all') || (b.eligible === 1 || b.eligible === true);
        return matchQ && matchElig;
      }});
      bPage = 1;
      renderBatters();
    }}

    function sortBatters(col) {{
      if (bSortCol === col) bSortAsc = !bSortAsc;
      else {{ bSortCol = col; bSortAsc = (col === 'player' || col === 'team' || col === 'rank'); }}
      curBatters.sort((a, b) => {{
        let v1 = a[col], v2 = b[col];
        if (typeof v1 === 'string') return bSortAsc ? v1.localeCompare(v2) : v2.localeCompare(v1);
        return bSortAsc ? v1 - v2 : v2 - v1;
      }});
      renderBatters();
    }}

    function renderBatters() {{
      const tbody = document.getElementById('batters-body');
      const start = (bPage - 1) * PAGE_SIZE;
      const pageRows = curBatters.slice(start, start + PAGE_SIZE);
      
      tbody.innerHTML = pageRows.map(b => `
        <tr onclick="showPlayerModal('batter', ${{b.player_id}})">
          <td class="rank-cell">${{b.rank ? '#' + Math.round(b.rank) : '—'}}</td>
          <td>
            <div class="player-name">${{b.player}}</div>
            <div class="team-tag">${{b.team}}</div>
          </td>
          <td><span class="badge" style="font-size: 11px;">${{b.team}}</span></td>
          <td class="num ${{b.PRR_10th_pct >= 0 ? 'positive' : 'negative'}}">${{b.PRR_10th_pct >= 0 ? '+' : ''}}${{b.PRR_10th_pct.toFixed(2)}}</td>
          <td class="num">${{b.pressure_rating >= 0 ? '+' : ''}}${{b.pressure_rating.toFixed(2)}} <span style="color: var(--text-muted); font-size: 11px;">(±${{b.pressure_sd.toFixed(2)}})</span></td>
          <td class="num" style="font-weight: 700; color: #fff;">${{b.pressure_SR.toFixed(1)}}</td>
          <td class="num" style="color: var(--text-muted);">${{b.usual_SR.toFixed(1)}}</td>
          <td class="num">${{b.pressure_balls}} <span style="color: var(--text-muted); font-size: 11px;">(${{Math.round(b.pressure_matches)}}m)</span></td>
          <td class="num">${{b.pressure_balls_per_dismissal ? b.pressure_balls_per_dismissal.toFixed(1) : '—'}}</td>
          <td class="num">${{b.pressure_dot_pct.toFixed(1)}}%</td>
          <td class="num ${{b.pct_appearances_above_expectation >= 50 ? 'positive' : ''}}">${{b.pct_appearances_above_expectation.toFixed(1)}}%</td>
          <td class="num" style="color: var(--accent-cyan); font-weight: 700;">${{(b.P_top10 * 100).toFixed(1)}}%</td>
        </tr>
      `).join('');

      document.getElementById('batter-page-info').innerText = `Showing ${{start + 1}}-${{Math.min(start + PAGE_SIZE, curBatters.length)}} of ${{curBatters.length}} batters`;
      document.getElementById('b-prev').disabled = bPage === 1;
      document.getElementById('b-next').disabled = start + PAGE_SIZE >= curBatters.length;
    }}

    function changeBatterPage(delta) {{
      bPage += delta;
      renderBatters();
    }}

    // Bowlers Filtering & Sorting
    function filterBowlers() {{
      const q = document.getElementById('bowler-search').value.toLowerCase();
      const elig = document.getElementById('bowler-eligibility').value;
      curBowlers = DATA.bowlers.filter(w => {{
        const matchQ = w.player.toLowerCase().includes(q) || w.team.toLowerCase().includes(q);
        const matchElig = (elig === 'all') || (w.eligible === 1 || w.eligible === true);
        return matchQ && matchElig;
      }});
      wPage = 1;
      renderBowlers();
    }}

    function sortBowlers(col) {{
      if (wSortCol === col) wSortAsc = !wSortAsc;
      else {{ wSortCol = col; wSortAsc = (col === 'player' || col === 'team' || col === 'rank'); }}
      curBowlers.sort((a, b) => {{
        let v1 = a[col], v2 = b[col];
        if (typeof v1 === 'string') return wSortAsc ? v1.localeCompare(v2) : v2.localeCompare(v1);
        return wSortAsc ? v1 - v2 : v2 - v1;
      }});
      renderBowlers();
    }}

    function renderBowlers() {{
      const tbody = document.getElementById('bowlers-body');
      const start = (wPage - 1) * PAGE_SIZE;
      const pageRows = curBowlers.slice(start, start + PAGE_SIZE);

      tbody.innerHTML = pageRows.map(w => `
        <tr onclick="showPlayerModal('bowler', ${{w.player_id}})">
          <td class="rank-cell">${{w.rank ? '#' + Math.round(w.rank) : '—'}}</td>
          <td>
            <div class="player-name">${{w.player}}</div>
            <div class="team-tag">${{w.team}}</div>
          </td>
          <td><span class="badge" style="font-size: 11px;">${{w.team}}</span></td>
          <td class="num ${{w.PRR_10th_pct >= 0 ? 'positive' : 'negative'}}">${{w.PRR_10th_pct >= 0 ? '+' : ''}}${{w.PRR_10th_pct.toFixed(2)}}</td>
          <td class="num">${{w.pressure_rating >= 0 ? '+' : ''}}${{w.pressure_rating.toFixed(2)}} <span style="color: var(--text-muted); font-size: 11px;">(±${{w.pressure_sd.toFixed(2)}})</span></td>
          <td class="num" style="font-weight: 700; color: #fff;">${{w.pressure_economy.toFixed(2)}}</td>
          <td class="num" style="color: var(--text-muted);">${{w.usual_economy.toFixed(2)}}</td>
          <td class="num">${{w.pressure_balls}} <span style="color: var(--text-muted); font-size: 11px;">(${{Math.round(w.pressure_matches)}}m)</span></td>
          <td class="num">${{w.pressure_balls_per_wicket ? w.pressure_balls_per_wicket.toFixed(1) : '—'}}</td>
          <td class="num">${{w.pressure_dot_pct.toFixed(1)}}%</td>
          <td class="num ${{w.pct_appearances_above_expectation >= 50 ? 'positive' : ''}}">${{w.pct_appearances_above_expectation.toFixed(1)}}%</td>
          <td class="num" style="color: var(--accent-cyan); font-weight: 700;">${{(w.P_top10 * 100).toFixed(1)}}%</td>
        </tr>
      `).join('');

      document.getElementById('bowler-page-info').innerText = `Showing ${{start + 1}}-${{Math.min(start + PAGE_SIZE, curBowlers.length)}} of ${{curBowlers.length}} bowlers`;
      document.getElementById('w-prev').disabled = wPage === 1;
      document.getElementById('w-next').disabled = start + PAGE_SIZE >= curBowlers.length;
    }}

    function changeBowlerPage(delta) {{
      wPage += delta;
      renderBowlers();
    }}

    // Sensitivity Table
    function renderSensitivity() {{
      const tbody = document.getElementById('sensitivity-body');
      tbody.innerHTML = DATA.sensitivity.map(s => `
        <tr>
          <td style="font-weight: 600; color: #fff;">${{s.variant}}</td>
          <td class="num">${{Number(s.pressure_deliveries).toLocaleString()}}</td>
          <td class="num" style="color: var(--accent-cyan); font-weight: 700;">${{s.batters_top10_overlap}} / 10 (${{s.batters_top10_overlap * 10}}%)</td>
          <td class="num" style="color: var(--accent-purple); font-weight: 700;">${{s.bowlers_top10_overlap}} / 10 (${{s.bowlers_top10_overlap * 10}}%)</td>
        </tr>
      `).join('');
    }}

    // Player Scorecard Modal
    function showPlayerModal(role, playerId) {{
      const list = role === 'batter' ? DATA.batters : DATA.bowlers;
      const p = list.find(x => x.player_id === playerId);
      if (!p) return;

      const isB = (role === 'batter');
      const modal = document.getElementById('player-modal');
      const body = document.getElementById('modal-body');

      body.innerHTML = `
        <div style="display: flex; align-items: center; justify-content: space-between; margin-bottom: 20px;">
          <div>
            <div style="display: flex; align-items: center; gap: 10px;">
              <h2 style="font-size: 22px; font-weight: 800; color: #fff;">${{p.player}}</h2>
              <span class="badge cyan">${{isB ? 'Batter' : 'Bowler'}}</span>
              ${{p.rank ? `<span class="badge gold">Rank #${{Math.round(p.rank)}}</span>` : ''}}
            </div>
            <p style="font-size: 13.5px; color: var(--text-muted); margin-top: 4px;">${{p.team}}</p>
          </div>
        </div>

        <div style="display: grid; grid-template-columns: repeat(2, 1fr); gap: 14px; margin-bottom: 20px;">
          <div class="glass-card" style="padding: 16px;">
            <div style="font-size: 11px; color: var(--text-muted); text-transform: uppercase;">PRR (10th Percentile)</div>
            <div style="font-size: 24px; font-weight: 800; color: ${{p.PRR_10th_pct >= 0 ? 'var(--accent-emerald)' : 'var(--accent-rose)'}};">
              ${{p.PRR_10th_pct >= 0 ? '+' : ''}}${{p.PRR_10th_pct.toFixed(2)}}
            </div>
            <div style="font-size: 11px; color: var(--text-muted);">Runs ${{isB ? 'added' : 'saved'}} / 100 balls</div>
          </div>

          <div class="glass-card" style="padding: 16px;">
            <div style="font-size: 11px; color: var(--text-muted); text-transform: uppercase;">Posterior Rating</div>
            <div style="font-size: 24px; font-weight: 800; color: var(--accent-cyan);">
              ${{p.pressure_rating >= 0 ? '+' : ''}}${{p.pressure_rating.toFixed(2)}}
            </div>
            <div style="font-size: 11px; color: var(--text-muted);">Uncertainty: ±${{p.pressure_sd.toFixed(2)}} SD</div>
          </div>
        </div>

        <div class="glass-card" style="padding: 20px; margin-bottom: 20px;">
          <h4 style="font-size: 13px; font-weight: 700; color: #fff; margin-bottom: 12px; text-transform: uppercase;">
            ${{isB ? 'Strike Rate Shift (Pressure vs Usual)' : 'Economy Rate Shift (Pressure vs Usual)'}}
          </h4>
          <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
            <span style="font-size: 13px;">High Pressure:</span>
            <span style="font-size: 15px; font-weight: 800; color: #fff;">${{isB ? p.pressure_SR.toFixed(1) : p.pressure_economy.toFixed(2)}}</span>
          </div>
          <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
            <span style="font-size: 13px;">Usual Baseline:</span>
            <span style="font-size: 14px; font-weight: 600; color: var(--text-muted);">${{isB ? p.usual_SR.toFixed(1) : p.usual_economy.toFixed(2)}}</span>
          </div>
          <div style="display: flex; justify-content: space-between; align-items: center;">
            <span style="font-size: 13px;">Estimated Pressure Lift:</span>
            <span style="font-size: 14px; font-weight: 700; color: ${{p.lift >= 0 ? 'var(--accent-emerald)' : 'var(--accent-rose)'}};">${{p.lift >= 0 ? '+' : ''}}${{p.lift.toFixed(2)}} runs/100</span>
          </div>
        </div>

        <div style="display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; margin-bottom: 20px;">
          <div class="glass-card" style="padding: 12px; text-align: center;">
            <div style="font-size: 11px; color: var(--text-muted);">${{isB ? 'Balls / Dismissal' : 'Balls / Wicket'}}</div>
            <div style="font-size: 16px; font-weight: 700; color: #fff; margin-top: 4px;">${{isB ? (p.pressure_balls_per_dismissal ? p.pressure_balls_per_dismissal.toFixed(1) : '—') : (p.pressure_balls_per_wicket ? p.pressure_balls_per_wicket.toFixed(1) : '—')}}</div>
          </div>
          <div class="glass-card" style="padding: 12px; text-align: center;">
            <div style="font-size: 11px; color: var(--text-muted);">Dot Ball %</div>
            <div style="font-size: 16px; font-weight: 700; color: #fff; margin-top: 4px;">${{p.pressure_dot_pct.toFixed(1)}}%</div>
          </div>
          <div class="glass-card" style="padding: 12px; text-align: center;">
            <div style="font-size: 11px; color: var(--text-muted);">Apps > Expectation</div>
            <div style="font-size: 16px; font-weight: 700; color: var(--accent-emerald); margin-top: 4px;">${{p.pct_appearances_above_expectation.toFixed(1)}}%</div>
          </div>
        </div>

        <div style="display: flex; justify-content: space-between; align-items: center; padding-top: 14px; border-top: 1px solid var(--card-border);">
          <span style="font-size: 12.5px; color: var(--text-muted);">${{p.pressure_balls}} balls faced across ${{Math.round(p.pressure_matches)}} matches</span>
          <div style="display: flex; gap: 8px;">
            <span class="badge purple">P(Top 10): ${{((p.P_top10 || 0) * 100).toFixed(1)}}%</span>
            <span class="badge gold">P(Top 3): ${{((p.P_top3 || 0) * 100).toFixed(1)}}%</span>
          </div>
        </div>
      `;

      modal.classList.add('active');
    }}

    function closeModal(e) {{
      if (!e || e.target.id === 'player-modal' || e.target.classList.contains('close-btn')) {{
        document.getElementById('player-modal').classList.remove('active');
      }}
    }}

    // Initialization
    window.addEventListener('DOMContentLoaded', () => {{
      renderTiers();
      filterBatters();
      filterBowlers();
      renderSensitivity();
    }});
  </script>
</body>
</html>
"""

with open(OUT_HTML, "w", encoding="utf-8") as f:
    f.write(html_content)

print(f"Successfully generated Glassmorphism Dashboard: {OUT_HTML} ({len(html_content)/1024:.1f} KB)")
