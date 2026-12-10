"""
Export METHODOLOGY.md to a professional Word Document (.docx) and PDF for submission.
Includes all executive summaries, mathematical formulations, evidence tables,
split-half & out-of-time reliability metrics, and embeds all generated figures.
"""
from pathlib import Path
import sys
import subprocess
import docx
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "outputs" / "tables"
FIGS = ROOT / "outputs" / "figures"
OUT_DOCX = ROOT / "METHODOLOGY.docx"
OUT_PDF = ROOT / "METHODOLOGY.pdf"

doc = docx.Document()

# Page setup: Standard Letter, 1.0 inch margins -> 6.5 inches printable width
for s in doc.sections:
    s.top_margin = Inches(1.0)
    s.bottom_margin = Inches(1.0)
    s.left_margin = Inches(1.0)
    s.right_margin = Inches(1.0)

# Professional Palette
COLOR_PRIMARY = RGBColor(0x1F, 0x3A, 0x5F)   # Deep Navy
COLOR_SECONDARY = RGBColor(0xE0, 0x7A, 0x1F) # Warm Amber / Orange
COLOR_DARK = RGBColor(0x22, 0x22, 0x22)      # Charcoal
COLOR_MUTED = RGBColor(0x66, 0x66, 0x66)     # Slate Grey

def set_run_font(run, font_name="Calibri", size_pt=11, bold=False, italic=False, color=COLOR_DARK):
    run.font.name = font_name
    run.font.size = Pt(size_pt)
    run.bold = bold
    run.italic = italic
    run.font.color.rgb = color

def add_title(text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(4)
    run = p.add_run(text)
    set_run_font(run, font_name="Calibri", size_pt=24, bold=True, color=COLOR_PRIMARY)

def add_subtitle(text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(14)
    run = p.add_run(text)
    set_run_font(run, font_name="Calibri", size_pt=12.5, italic=True, color=COLOR_SECONDARY)

def add_h1(text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(16)
    p.paragraph_format.space_after = Pt(6)
    run = p.add_run(text)
    set_run_font(run, font_name="Calibri", size_pt=15, bold=True, color=COLOR_PRIMARY)

def add_h2(text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(11)
    p.paragraph_format.space_after = Pt(4)
    run = p.add_run(text)
    set_run_font(run, font_name="Calibri", size_pt=12.5, bold=True, color=COLOR_PRIMARY)

def add_body(text, bold_prefix=None):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(5)
    p.paragraph_format.line_spacing = 1.15
    if bold_prefix:
        r_pre = p.add_run(bold_prefix)
        set_run_font(r_pre, font_name="Calibri", size_pt=10.5, bold=True, color=COLOR_DARK)
    run = p.add_run(text)
    set_run_font(run, font_name="Calibri", size_pt=10.5, color=COLOR_DARK)
    return p

def add_bullet(text, bold_prefix=None):
    p = doc.add_paragraph(style='List Bullet')
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.line_spacing = 1.15
    if bold_prefix:
        r_pre = p.add_run(bold_prefix)
        set_run_font(r_pre, font_name="Calibri", size_pt=10.5, bold=True, color=COLOR_DARK)
    run = p.add_run(text)
    set_run_font(run, font_name="Calibri", size_pt=10.5, color=COLOR_DARK)

def style_table(table, col_widths):
    """Enforces strict page width compliance (max 6.5 inches), centered alignment, and professional styling."""
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, row in enumerate(table.rows):
        trPr = row._tr.get_or_add_trPr()
        trPr.append(parse_xml(r'<w:cantSplit {}/>'.format(nsdecls('w'))))
        
        if i == 0:
            trPr.append(parse_xml(r'<w:tblHeader {}/>'.format(nsdecls('w'))))
            for cell in row.cells:
                shading_elm = parse_xml(r'<w:shd {} w:fill="1F3A5F"/>'.format(nsdecls('w')))
                cell._tc.get_or_add_tcPr().append(shading_elm)
                for p in cell.paragraphs:
                    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    for r in p.runs:
                        set_run_font(r, font_name="Calibri", size_pt=9, bold=True, color=RGBColor(255, 255, 255))
        else:
            bg_color = "F7F9FB" if i % 2 == 1 else "FFFFFF"
            for cell in row.cells:
                shading_elm = parse_xml(r'<w:shd {} w:fill="{}"/>'.format(nsdecls('w'), bg_color))
                cell._tc.get_or_add_tcPr().append(shading_elm)
                for p in cell.paragraphs:
                    for r in p.runs:
                        set_run_font(r, font_name="Calibri", size_pt=8.5, color=COLOR_DARK)
        
        for cell in row.cells:
            tcPr = cell._tc.get_or_add_tcPr()
            tcMar = parse_xml(r'<w:tcMar {}><w:top w:w="70" w:type="dxa"/><w:bottom w:w="70" w:type="dxa"/><w:left w:w="100" w:type="dxa"/><w:right w:w="100" w:type="dxa"/></w:tcMar>'.format(nsdecls('w')))
            tcPr.append(tcMar)
            
    for row in table.rows:
        for j, w in enumerate(col_widths):
            if j < len(row.cells):
                row.cells[j].width = Inches(w)

def add_image_box(img_path, caption, width=Inches(6.0)):
    if Path(img_path).exists():
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(6)
        p.paragraph_format.space_after = Pt(2)
        doc.add_picture(str(img_path), width=width)
        p_cap = doc.add_paragraph()
        p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_cap.paragraph_format.space_before = Pt(2)
        p_cap.paragraph_format.space_after = Pt(8)
        r_cap = p_cap.add_run(caption)
        set_run_font(r_cap, font_name="Calibri", size_pt=9, italic=True, color=COLOR_MUTED)

# ==============================================================================
# Document Construction
# ==============================================================================

add_title("Pressure Reliability Engine")
add_subtitle("Identifying the Most Reliable T20 Players Under Pressure — SupeRR Selector S2 Round 1")

add_body("Author: Senior Sports-Analytics Engineer & Statistician | Submission Date: November 2026")
add_body("Trained strictly on the provided historical dataset (IPL 2022-26 + T20Is 2022-26). All results, models, and tables are fully reproducible via fixed seed 42.")

# --- Executive Summary ---
add_h1("Executive Summary: Official Top-10 Submission Lists")
add_body("Below are the two ordered top-10 lists required for submission on Unstop. Rankings are sorted strictly by the Pressure Reliability Rating (PRR)—the 10th percentile of the player's posterior rating distribution (mean - 1.2816 sd), representing the performance level we are 90% statistically confident the player exceeds under pressure (opposition-adjusted, in runs per 100 deliveries).")

# Batters Top 10 Summary
add_h2("Top 10 Batters Under Pressure (Selected for Unstop)")
pb = pd.read_csv(TABLES / "player_table_batters.csv")
top_b = pb[pb.eligible].head(10)

tbl_b = doc.add_table(rows=1, cols=8)
hdr_b = tbl_b.rows[0].cells
hdr_b[0].text = "Rank"
hdr_b[1].text = "Player"
hdr_b[2].text = "Team"
hdr_b[3].text = "PRR (10th %)"
hdr_b[4].text = "Rating (SD)"
hdr_b[5].text = "Press SR"
hdr_b[6].text = "Apps > Exp"
hdr_b[7].text = "P(Top 10)"
for _, r in top_b.iterrows():
    row_cells = tbl_b.add_row().cells
    row_cells[0].text = f"{int(r['rank'])}"
    row_cells[1].text = str(r['player'])
    row_cells[2].text = str(r['team'])
    row_cells[3].text = f"{r['PRR_10th_pct']:+.2f}"
    row_cells[4].text = f"{r['pressure_rating']:+.2f} (±{r['pressure_sd']:.2f})"
    row_cells[5].text = f"{r['pressure_SR']:.1f}"
    row_cells[6].text = f"{r['pct_appearances_above_expectation']:.1f}%"
    row_cells[7].text = f"{r['P_top10']*100:.1f}%"
style_table(tbl_b, [0.45, 1.40, 1.15, 0.65, 0.85, 0.65, 0.65, 0.70])

# Bowlers Top 10 Summary
add_h2("Top 10 Bowlers Under Pressure (Selected for Unstop)")
pw = pd.read_csv(TABLES / "player_table_bowlers.csv")
top_w = pw[pw.eligible].head(10)

tbl_w = doc.add_table(rows=1, cols=8)
hdr_w = tbl_w.rows[0].cells
hdr_w[0].text = "Rank"
hdr_w[1].text = "Player"
hdr_w[2].text = "Team"
hdr_w[3].text = "PRR (10th %)"
hdr_w[4].text = "Rating (SD)"
hdr_w[5].text = "Press Econ"
hdr_w[6].text = "Apps > Exp"
hdr_w[7].text = "P(Top 10)"
for _, r in top_w.iterrows():
    row_cells = tbl_w.add_row().cells
    row_cells[0].text = f"{int(r['rank'])}"
    row_cells[1].text = str(r['player'])
    row_cells[2].text = str(r['team'])
    row_cells[3].text = f"{r['PRR_10th_pct']:+.2f}"
    row_cells[4].text = f"{r['pressure_rating']:+.2f} (±{r['pressure_sd']:.2f})"
    row_cells[5].text = f"{r['pressure_economy']:.2f}"
    row_cells[6].text = f"{r['pct_appearances_above_expectation']:.1f}%"
    row_cells[7].text = f"{r['P_top10']*100:.1f}%"
style_table(tbl_w, [0.45, 1.40, 1.15, 0.65, 0.85, 0.65, 0.65, 0.70])

add_image_box(FIGS / "fig3_top10_batters.png", "Figure 1: Top 10 Batters under pressure with 80% posterior uncertainty intervals (Forest Plot).", width=Inches(5.8))
add_image_box(FIGS / "fig3_top10_bowlers.png", "Figure 2: Top 10 Bowlers under pressure with 80% posterior uncertainty intervals (Forest Plot).", width=Inches(5.8))

# --- Section 1: Pressure Definition ---
add_h1("1. Pressure Definition & Match Context Separation")
add_body("Pressure in T20 cricket is an interplay of time scarcity, dismissal hazard, and win equity volatility. We define pressure dynamically using the Leverage Index (LI), derived from an out-of-fold Win Probability (WP) model:")
add_body("LI = E[|WP(t+1) - WP(t)|] / 0.0129", bold_prefix="Leverage Index Formula: ")
add_body("Where 0.0129 is the league-wide expected win probability swing per ball. An LI of 1.0 represents an average ball; LI = 3.0 represents a situation three times more volatile than average.")

add_h2("The Primary Pressure Gate: LI >= 1.5 and <= 60 Balls Remaining")
add_body("Why the late-innings gate? Early in a huge chase (e.g. chasing 210), mathematical leverage is elevated because top-order wickets swing projected win probability substantially. However, teams do not experience overs 1-5 as execution pressure; top-order batters still have tactical time to rebuild, rotate strike, and absorb dots. Genuine endgame pressure occurs in the second half of the innings (overs 11-20), where deliveries are scarce, every dot ball escalates the required rate, and errors are immediately fatal.")

add_image_box(FIGS / "fig1_wp_calibration.png", "Figure 3: Out-of-fold Win Probability Calibration (Innings 1 setting target vs Innings 2 chases).", width=Inches(6.0))

add_h2("Empirical Separation: Pressure Tiers vs Ordinary Play")
tiers = pd.read_csv(TABLES / "pressure_tier_profile.csv")
tbl_t = doc.add_table(rows=1, cols=7)
hdr_t = tbl_t.rows[0].cells
hdr_t[0].text = "Tier"
hdr_t[1].text = "Deliveries"
hdr_t[2].text = "Mean LI"
hdr_t[3].text = "Balls Left"
hdr_t[4].text = "Wkts Down"
hdr_t[5].text = "Req Rate"
hdr_t[6].text = "Wicket %"
for _, r in tiers.iterrows():
    row_cells = tbl_t.add_row().cells
    row_cells[0].text = str(r['tier'])
    row_cells[1].text = f"{int(r['deliveries']):,}"
    row_cells[2].text = f"{r['mean_LI']:.2f}"
    row_cells[3].text = f"{r['avg_balls_left']:.1f}"
    row_cells[4].text = f"{r['avg_wkts_down']:.2f}"
    row_cells[5].text = f"{r['avg_req_rate']:.1f}" if pd.notna(r['avg_req_rate']) else "—"
    row_cells[6].text = f"{r['wicket_%']:.1f}%"
style_table(tbl_t, [1.70, 0.80, 0.75, 0.75, 0.75, 0.85, 0.90])

add_image_box(FIGS / "fig2_pressure_tiers.png", "Figure 4: Empirical separation across pressure tiers (Leverage, Wickets down, Dismissal rate, Dot balls).", width=Inches(6.2))

# --- Section 2: Performance Measurement ---
add_h1("2. Performance Measurement: Run-Equivalent Impact (REI)")
add_body("Traditional metrics (strike rate, economy) ignore game context, while raw Win Probability Added (WPA) over-rewards players fortunate enough to bat or bowl during close finishes. We formulate Run-Equivalent Impact (REI) to place every ball on a leverage-neutral scale in runs:")
add_body("REI = (WP_effective - WP_pre) / max(rho, 0.0015)", bold_prefix="REI Formula: ")
add_body("Where rho is the win probability gained per run in that specific state. Crucially:")
add_bullet("Dynamic Wicket Pricing: Wickets are priced by state (median implied value ~8.93 runs), scaling from ~14 runs in powerplay to 3-5 runs in the final over.", bold_prefix="State-dependent wickets: ")
add_bullet("Byes and Leg-Byes are counted as dot balls for both batter and bowler (fielding noise removed).", bold_prefix="Fair attribution: ")
add_bullet("Run-outs and retire-outs are not charged to the bowler (evaluated as if no wicket fell).", bold_prefix="Bowler protection: ")
add_bullet("Wides and illegal balls are charged exclusively to the bowler; the batter is not penalized.", bold_prefix="Illegal deliveries: ")

# --- Section 3: Fair Comparisons & Shrinkage ---
add_h1("3. Fair Comparisons, Opposition Adjustments & Shrinkage")
add_body("To compare players fairly across IPL franchises and international teams with widely varying sample sizes, we formulate a single joint random-effects (ridge / BLUP) model:")
add_body("REI = fixed_effects(intercept, H, T20I, inn2) + [b_i + c_i*H] - [w_j + d_j*H] + e", bold_prefix="Joint BLUP Equation: ")
add_bullet("Opposition Quality Adjustment: Batters and bowlers appear in the exact same equation. Facing Jasprit Bumrah or Sunil Narine is naturally credited.", bold_prefix="Opposition-adjusted: ")
add_bullet("IPL vs T20I Bridging: Players competing in both tournaments bridge the rating scale, with a fixed effect adjusting for league baseline differences.", bold_prefix="Cross-tournament: ")
add_bullet("Shrinkage to General Baseline: Micro-samples are shrunk to the player's own baseline (b_i, w_j), preventing lucky streaks from dominating.", bold_prefix="Empirical Bayes BLUP: ")

add_h2("The Null Result on 'Clutch Lift'")
add_body("Match-grouped cross-validation of penalty parameters preferred the maximum penalty (lambda >= 100,000) for pressure lift, demonstrating that individual clutch lift is statistically undetectable from sample noise. In our primary model, we apply a weak regularized lift (lambda = 6,000, prior SD ~3.5 runs/100 balls), and verify that our zero-lift sensitivity model yields an identical top 10.")

# --- Section 4: Reliability & Out-of-Time Testing ---
add_h1("4. Reliability Checks & Diagnostic Validations")

add_h2("Split-Half Reliability (Random Match Halves)")
add_body("Partitioning all 814 matches randomly into two disjoint halves reveals that raw pressure averages are pure noise, whereas regularized ratings provide robust repeatable signal:")
r_split = pd.read_csv(TABLES / "reliability_split_half.csv")
tbl_s = doc.add_table(rows=1, cols=5)
hdr_s = tbl_s.rows[0].cells
hdr_s[0].text = "Role"
hdr_s[1].text = "Players (N>=20)"
hdr_s[2].text = "Shrunk Rating (P_i)"
hdr_s[3].text = "Raw Pressure Mean"
hdr_s[4].text = "Usual Baseline Level"
for _, r in r_split.iterrows():
    row_cells = tbl_s.add_row().cells
    row_cells[0].text = "Batters" if r['role'] == 'bat' else "Bowlers"
    row_cells[1].text = f"{int(r['n_players'])}"
    row_cells[2].text = f"{r['corr_shrunk_pressure_rating']:+.3f}"
    row_cells[3].text = f"{r['corr_raw_pressure_mean']:+.3f}"
    row_cells[4].text = f"{r['corr_usual_level']:+.3f}"
style_table(tbl_s, [1.30, 1.10, 1.35, 1.35, 1.40])

add_h2("Out-of-Time Generalization (Train < 2025, Predict 2025+)")
add_body("Testing out-of-time stability on unseen future matches confirms that the model soundly beats the league average baseline for batters (24.1% reduction in MSE) and prevents catastrophic overfitting:")
r_oot = pd.read_csv(TABLES / "reliability_out_of_time.csv")
tbl_o = doc.add_table(rows=1, cols=6)
hdr_o = tbl_o.rows[0].cells
hdr_o[0].text = "Role"
hdr_o[1].text = "Test Players"
hdr_o[2].text = "Model Rating MSE"
hdr_o[3].text = "League Avg MSE"
hdr_o[4].text = "Raw All Balls MSE"
hdr_o[5].text = "Raw Pressure MSE"
for _, r in r_oot.iterrows():
    row_cells = tbl_o.add_row().cells
    row_cells[0].text = "Batters" if r['role'] == 'bat' else "Bowlers"
    row_cells[1].text = f"{int(r['n_players'])}"
    row_cells[2].text = f"{r['mse_model_pressure_rating']:.4f}"
    row_cells[3].text = f"{r['mse_league_average']:.4f}"
    row_cells[4].text = f"{r['mse_raw_all_deliveries_mean']:.4f}"
    row_cells[5].text = f"{r['mse_raw_pressure_mean']:.4f}"
style_table(tbl_o, [1.10, 0.90, 1.15, 1.10, 1.15, 1.10])

add_image_box(FIGS / "fig4_shrinkage_batters.png", "Figure 5: Shrinkage pulls small-sample raw extremes inward towards true ability (Batters).", width=Inches(5.0))
add_image_box(FIGS / "fig4_shrinkage_bowlers.png", "Figure 6: Shrinkage pulls small-sample raw extremes inward towards true ability (Bowlers).", width=Inches(5.0))

# --- Section 5: Sensitivity & Robustness ---
add_h1("5. Sensitivity Analysis Across Alternative Pressure Definitions")
add_body("Refitting across 9 structural variants demonstrates that the top 10 core is highly robust:")
sens = pd.read_csv(TABLES / "sensitivity_top10_overlap.csv")
tbl_v = doc.add_table(rows=1, cols=4)
hdr_v = tbl_v.rows[0].cells
hdr_v[0].text = "Perturbation Variant"
hdr_v[1].text = "Pressure Deliveries"
hdr_v[2].text = "Batters Overlap"
hdr_v[3].text = "Bowlers Overlap"
for _, r in sens.iterrows():
    row_cells = tbl_v.add_row().cells
    row_cells[0].text = str(r['variant'])
    row_cells[1].text = f"{int(r['pressure_deliveries']):,}"
    row_cells[2].text = f"{int(r['batters_top10_overlap'])} / 10"
    row_cells[3].text = f"{int(r['bowlers_top10_overlap'])} / 10"
style_table(tbl_v, [2.90, 1.20, 1.20, 1.20])

# --- Section 6: Confidence & Limitations ---
add_h1("6. Confidence Statements & Critical Limitations")
add_bullet("Firm Ranks (High Confidence): Suryakumar Yadav (P=97.5%), Heinrich Klaasen (89.3%), and Tim David (84.0%) are statistically distinct from the rest of the batting cohort. Sunil Narine (74.2%), Rashid Khan (70.9%), and Varun Chakravarthy (69.2%) form an elite, distinct bowling tier.", bold_prefix="Firm Selections: ")
add_bullet("Coin-Flips (Boundary Positions): Batters ranked 7-10 (Pooran, Rahul, Karthik, Dube) and bowlers ranked 8-10 (Axar, Rauf, Bumrah) have overlapping posterior intervals. Only the top ~6 per list are separated with high certainty.", bold_prefix="Boundary Uncertainty: ")
add_bullet("Pressure is Dominantly a Chase Phenomenon: 93.9% of primary high-pressure balls occur in Innings 2 chases. Innings 1 win probability is intrinsically flat (AUC ~0.71), leaving first-innings death specialists under-represented.", bold_prefix="Chase Dominance: ")
add_bullet("Score Reconstruction Residuals: Reconstructing missing extras from victory margins incurs ~1.7 runs median error, introducing minor target boundary noise.", bold_prefix="Data Granularity: ")

# Save Document
doc.save(str(OUT_DOCX))
print(f"Successfully generated DOCX: {OUT_DOCX}")

# Attempt automatic PDF generation if Word COM is available on Windows
if sys.platform == "win32":
    try:
        ps_script = f"""
        $word = New-Object -ComObject Word.Application
        $word.Visible = $false
        $doc = $word.Documents.Open('{OUT_DOCX.resolve()}')
        $doc.SaveAs('{OUT_PDF.resolve()}', 17)
        $doc.Close()
        $word.Quit()
        """
        res = subprocess.run(["powershell", "-NoProfile", "-Command", ps_script], capture_output=True, text=True, timeout=30)
        if OUT_PDF.exists():
            print(f"Successfully generated PDF via Word COM: {OUT_PDF}")
        else:
            print("Note: PDF conversion finished, but PDF file not found.")
    except Exception as e:
        print(f"Note: Word COM PDF export skipped ({e}). DOCX file is ready.")
