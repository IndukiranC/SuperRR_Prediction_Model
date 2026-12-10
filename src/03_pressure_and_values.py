"""
Stage 3 - Define PRESSURE and measure what each delivery was worth.

PRESSURE (primary definition, learned from the data in stage 2)
  Leverage Index (LI) of a delivery = expected |change in win probability| on that ball, divided by the average
  over all deliveries (LI = 1 is an average ball). It folds together required rate, wickets in hand, balls left and
  closeness of the contest, because the win-probability model was trained on exactly those inputs.
  HIGH PRESSURE  = LI >= 1.5  AND  <= 60 balls remaining (second half of an innings).
  The stage gate is there because the WP model is also very sensitive in the first overs of a big chase (early wicket
  while chasing 190 'moves' WP a lot) - that is stakes, but not the time-pressure players describe.

VALUE OF A DELIVERY (REI = run-equivalent impact)
  REI = (WP after - WP before) / (WP gained per run in that state). It is in runs, negative = hurt the batting side,
  and it is leverage-neutral, so a ball in a dead game and a ball in a tight finish are on the same scale. Wickets are
  priced by the state (an early wicket in a big chase costs more runs than a late one), not by a flat constant.
  Run-outs / retired-out are not credited to the bowler; byes and leg-byes are treated as dot balls for both players.
"""
import numpy as np
import pandas as pd
from common import *

d = pd.read_pickle(INTERIM / "deliveries.pkl").reset_index(drop=True)
s = pd.read_pickle(INTERIM / "state_values.pkl")
assert (s.row.values == np.arange(len(d))).all()

d["li"] = s.li_raw / s.li_raw.mean()
d["wp_pre"] = s.wp_pre
d["wp_post"] = s.wp_post
d["rho"] = s.rho
d["wk_cost_wp"] = s.wk_cost

# ---- pressure flags: primary + sensitivity variants -------------------------------------------------
d["need"] = np.where(d.innings == 2, d.target - d.runs_pre, np.nan)
d["rrr"] = np.where(d.innings == 2, 6 * d.need / d.balls_rem_pre.clip(lower=1), np.nan)
late60 = d.balls_rem_pre <= 60
d["H"] = ((d.li >= 1.5) & late60).astype(int)                                  # primary
d["H_li125"] = ((d.li >= 1.25) & late60).astype(int)
d["H_li200"] = ((d.li >= 2.0) & late60).astype(int)
d["H_late48"] = ((d.li >= 1.5) & (d.balls_rem_pre <= 48)).astype(int)
d["H_late72"] = ((d.li >= 1.5) & (d.balls_rem_pre <= 72)).astype(int)
# rule-based definition that does not use the win-probability model at all
d["H_rule"] = ((d.innings == 2) & (d.balls_rem_pre <= 60) & (d.wkts_pre >= 2) & (d.rrr >= 8) & (d.rrr <= 18)).astype(int)
# innings-balanced variant: leverage normalised within innings so first-innings collapses/death overs can qualify
li_in = d.li / d.groupby("innings").li.transform("mean")
d["H_bal"] = ((li_in >= 1.5) & late60).astype(int)

# ---- value of each delivery ---------------------------------------------------------------------------
rho_eff = np.maximum(s.rho.values, 0.0015)
no_bowler_credit = d.dismissal_type.isin(["RunOut", "Retire Out", "Obstracting the field", "Obstructing the field"]).values
wp_eff = s.wp_post.values.copy()
bye_like = d.et.isin(["byes", "legbyes"]).values
wp_eff[bye_like] = s.wp_dot.values[bye_like]                                   # byes/leg-byes = dot ball for both players
nw = (d.is_wicket.values == 1) & no_bowler_credit
wp_eff[nw] = s.wp_nowkt.values[nw]                                             # run-outs etc.: as if no wicket fell
d["rei"] = np.clip((wp_eff - s.wp_pre.values) / rho_eff, -25, 25)             # batting-side perspective, in runs
d["wpa"] = wp_eff - s.wp_pre.values
d["is_wide"] = (d.et == "wide").astype(int)
d["dot"] = ((d.runs == 0) & (d.is_wicket == 0) & (d.is_wide == 0)).astype(int)
d["bnd"] = ((d.runs >= 4)).astype(int)
d["bowler_wkt"] = ((d.is_wicket == 1) & ~no_bowler_credit).astype(int)
d.to_pickle(INTERIM / "ball_values.pkl")

# ---- how well does pressure separate from ordinary play? --------------------------------------------
r = d[d.comp_type.isin(["IPL", "T20I"])].copy()
r["bat_ball"] = r.is_wide == 0
late_r = r.balls_rem_pre <= 60
r["tier"] = "ordinary (early/low)"
r.loc[(r.H == 0) & (r.li >= 1.0) & ~late_r, "tier"] = "early but high-leverage"
r.loc[(r.H == 0) & (r.li < 1.0) & late_r, "tier"] = "late but low-leverage"
r.loc[(r.H == 0) & (r.li >= 1.0) & late_r, "tier"] = "late, medium leverage"
r.loc[r.H == 1, "tier"] = "HIGH pressure"
def summ(g):
    b = g[g.bat_ball]
    return pd.Series({
        "deliveries": len(g), "share_%": 100 * len(g) / len(r), "mean_LI": g.li.mean(), "avg_balls_left": g.balls_rem_pre.mean(),
        "avg_wkts_down": g.wkts_pre.mean(), "avg_req_rate": g.rrr.mean(), "avg_|WP-0.5|": (g.wp_pre - .5).abs().mean(),
        "strike_rate": 100 * b.runs.mean(), "dot_%": 100 * b["dot"].mean(), "boundary_%": 100 * b.bnd.mean(),
        "wicket_%": 100 * (b.is_wicket.mean()), "mean_|WPA|/ball": g.wpa.abs().mean(), "sd_REI": g.rei.std()})
tiers = r.groupby("tier").apply(summ, include_groups=False).round(3)
order = ["HIGH pressure", "late, medium leverage", "late but low-leverage", "early but high-leverage", "ordinary (early/low)"]
tiers = tiers.loc[[t for t in order if t in tiers.index]]
tiers.to_csv(TABLES / "pressure_tier_profile.csv")
print(tiers.T.round(2).to_string())

# like-for-like (same over, same wickets down): does a high-pressure ball differ from an ordinary one?
lf = r[(r.balls_rem_pre <= 60) & r.bat_ball]
lf = lf.assign(wk_b=lf.wkts_pre.clip(upper=7))
cmp = lf.groupby(["innings", "H"]).agg(n=("runs", "size"), sr=("runs", lambda x: 100 * x.mean()), dot=("dot", "mean"),
                                       bnd=("bnd", "mean"), wkt=("is_wicket", "mean"), rei=("rei", "mean")).round(3)
cmp.to_csv(TABLES / "pressure_vs_ordinary_late_overs.csv")
print(cmp)
print("high-pressure deliveries in IPL+T20I:", int(r.H.sum()), f"({r.H.mean():.1%}); innings-1 share {r[r.H == 1].innings.eq(1).mean():.1%}")
print("variant sizes:", {k: int(r[k].sum()) for k in ["H", "H_li125", "H_li200", "H_late48", "H_late72", "H_rule", "H_bal"]})
