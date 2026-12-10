"""Stage 6 - figures."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import *

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 130})
NAVY, ORANGE, GREY = "#1f3a5f", "#e07a1f", "#9aa3ad"

# 1) win-probability calibration ------------------------------------------------------------
cal = pd.read_csv(TABLES / "wp_calibration.csv")
fig, ax = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
for a, (inn, ttl) in zip(ax, [(1, "Innings 1 (setting a target)"), (2, "Innings 2 (chasing)")]):
    c = cal[cal.inn == inn]
    a.plot([0, 1], [0, 1], color=GREY, ls="--", lw=1)
    a.plot(c.mean_pred, c.observed, "o-", color=NAVY)
    a.set_title(ttl)
    a.set_xlabel("predicted win probability (out-of-fold)")
ax[0].set_ylabel("observed win rate")
plt.tight_layout()
plt.savefig(FIGS / "fig1_wp_calibration.png")
plt.close()

# 2) pressure tiers -------------------------------------------------------------------------
t = pd.read_csv(TABLES / "pressure_tier_profile.csv").set_index("tier")
fig, ax = plt.subplots(1, 4, figsize=(12, 3.4))
for a, col, ttl in zip(ax, ["mean_LI", "avg_wkts_down", "wicket_%", "dot_%"],
                       ["Leverage (1 = average ball)", "Wickets down", "Wicket rate per ball faced (%)", "Dot-ball rate (%)"]):
    cols = [ORANGE if i == "HIGH pressure" else NAVY for i in t.index]
    a.barh(range(len(t)), t[col], color=cols)
    a.set_yticks(range(len(t)))
    a.set_yticklabels(t.index if col == "mean_LI" else [""] * len(t), fontsize=8)
    a.set_title(ttl, fontsize=9)
    a.invert_yaxis()
plt.tight_layout()
plt.savefig(FIGS / "fig2_pressure_tiers.png")
plt.close()

# 3) forest plots of the top 10 --------------------------------------------------------------
for role, fn in (("batters", "player_table_batters.csv"), ("bowlers", "player_table_bowlers.csv")):
    p = pd.read_csv(TABLES / fn)
    p = p[p.eligible].head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    y = np.arange(len(p))
    ax.hlines(y, p.pressure_rating - 1.2816 * p.pressure_sd, p.pressure_rating + 1.2816 * p.pressure_sd, color=GREY, lw=3, label="80% interval")
    ax.scatter(p.pressure_rating, y, color=ORANGE, zorder=3, s=45, label="pressure rating (shrunk)")
    ax.scatter(p.PRR_10th_pct, y, color=NAVY, marker="|", s=250, zorder=3, label="PRR = 10th percentile (ranking score)")
    ax.axvline(0, color="k", lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{int(r)}. {n}" for r, n in zip(p["rank"], p.player)])
    ax.set_xlabel("runs above expectation per 100 pressure deliveries" + (" (runs saved)" if role == "bowlers" else ""))
    ax.set_title(f"Top-10 {role} under pressure, with uncertainty")
    ax.legend(fontsize=8, loc="lower right")
    plt.tight_layout()
    plt.savefig(FIGS / f"fig3_top10_{role}.png")
    plt.close()

# 4) why shrinkage: raw pressure mean vs model ----------------------------------------------
for role, fn in (("batters", "player_table_batters.csv"), ("bowlers", "player_table_bowlers.csv")):
    p = pd.read_csv(TABLES / fn)
    p = p[p.eligible]
    rawc = "raw_pressure_REI_per100" if role == "batters" else "raw_pressure_REI_per100_against"
    x = p[rawc] * (1 if role == "batters" else -1)
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    ax.scatter(x, p.pressure_rating, s=p.pressure_balls / 3, color=NAVY, alpha=0.7)
    lim = [min(x.min(), p.pressure_rating.min()) - 5, max(x.max(), p.pressure_rating.max()) + 5]
    ax.plot(lim, lim, color=GREY, ls="--", lw=1)
    ax.set_xlabel("raw pressure impact per 100 balls (noisy)")
    ax.set_ylabel("model pressure rating (shrunk, opposition-adjusted)")
    ax.set_title(f"{role.capitalize()}: shrinkage pulls small samples inward\n(bubble size = pressure balls)", fontsize=9)
    plt.tight_layout()
    plt.savefig(FIGS / f"fig4_shrinkage_{role}.png")
    plt.close()
print("figures written:", sorted(p.name for p in FIGS.glob("*.png")))
