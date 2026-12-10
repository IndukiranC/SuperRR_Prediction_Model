"""
Stage 1 - Build the delivery-level modelling table from the supplied data pack.

Findings about the data that drive this script (all checked, see outputs/tables/extras_model.json):
  * `runs` is bat-runs only. Wides, byes, leg-byes and the no-ball penalty are NOT in it, so team
    scores are reconstructed. `extras1_runs` is an extras *code*, not a run count.
  * The size of each extras type is ESTIMATED from this data by regressing the official run margin of
    'won by N runs' matches on extras-count differences between the two innings.
  * Matches with DLS / revised overs, no result, or fewer than 2 normal innings are excluded.
  * Super-over innings (3, 4) are excluded.
"""
import json
import numpy as np
import pandas as pd
from common import *

b = pd.read_csv(RAW / "ball_by_ball.csv")
m = pd.read_csv(RAW / "matches.csv")
c = pd.read_csv(RAW / "competitions.csv")

m = m.merge(c[["comp_id", "comp_name", "match_format"]], on="comp_id", how="left")
m["match_date"] = pd.to_datetime(m["match_date"])
m["comp_type"] = np.where(m.comp_name.str.contains("IPL", na=False), "IPL",
                          np.where(m.match_format.eq("T20I"), "T20I", "OTHER_T20"))

b = b[b.innings.isin([1, 2])].copy()
b = b.sort_values(["match_id", "innings", "innings_ball_num"]).reset_index(drop=True)
b["et"] = b.extras_type.fillna("none")
b["legal"] = (~b.et.isin(ILLEGAL)).astype(int)

# ------------------------------------------------------------------ extras model (learned from this data)
for k in ["wide", "Overstep", "legbyes", "byes"]:
    b["n_" + k] = (b.et == k).astype(int)
inn = (b.groupby(["match_id", "innings"])
        .agg(bat=("runs", "sum"), wide=("n_wide", "sum"), nb=("n_Overstep", "sum"),
             lb=("n_legbyes", "sum"), by=("n_byes", "sum")).reset_index())
w = inn.pivot(index="match_id", columns="innings")
w.columns = [f"{a}{i}" for a, i in w.columns]
w = w.reset_index()
mm = m.merge(w, on="match_id")
mm = mm[mm.revised_target.isna() & mm.first_inn_revised_overs.isna() & mm.second_inn_revised_overs.isna()]
mm["N"] = mm.result.str.extract(r"by (\d+) [Rr]uns?", expand=False).astype(float)
d = mm.dropna(subset=["N"]).copy()
d["resid"] = d.N - (d.bat1 - d.bat2)
d = d[d.resid.abs() < 30]  # drop obvious data glitches
X = np.column_stack([d.wide1 - d.wide2, d.nb1 - d.nb2, d.lb1 - d.lb2, d.by1 - d.by2])
y = d.resid.values
beta = np.linalg.lstsq(X, y, rcond=None)[0]
rng = np.random.default_rng(SEED)
bs = np.array([np.linalg.lstsq(X[i], y[i], rcond=None)[0] for i in (rng.integers(0, len(d), len(d)) for _ in range(500))])
lo, hi = np.percentile(bs, [5, 95], axis=0)
names = ["wide", "no_ball", "legbye", "bye"]
json.dump({"n_matches_used": int(len(d)),
           "estimate": {k: round(float(v), 3) for k, v in zip(names, beta)},
           "ci90": {k: [round(float(a), 3), round(float(z), 3)] for k, a, z in zip(names, lo, hi)}},
          open(TABLES / "extras_model.json", "w"), indent=1)
extras_runs = {"wide": beta[0], "Overstep": beta[1], "other": beta[1], "legbyes": beta[2], "byes": beta[3],
               "Penalty": 5.0, "none": 0.0}
print("extras runs per event:", {k: round(float(v), 2) for k, v in extras_runs.items()})

# ------------------------------------------------------------------ match eligibility
ok = (m.win_team_id.notna() & m.revised_target.isna() & m.first_inn_revised_overs.isna()
      & m.second_inn_revised_overs.isna()
      & ~m.result.str.contains("No Result|Abandoned|Tie|tied", case=False, na=False))
ok &= m.match_id.map(b.groupby("match_id").innings.nunique()).eq(2)
print("matches total", m.match_id.nunique(), "| excluded", int((~ok).sum()))
m = m[ok].copy()
b = b[b.match_id.isin(m.match_id)].copy()

# ------------------------------------------------------------------ state reconstruction
b["team_runs_ball"] = b.runs + b.et.map(extras_runs).fillna(0.0)
g = b.groupby(["match_id", "innings"])
b["cum_runs"] = g.team_runs_ball.cumsum()
b["cum_wkts"] = g.is_wicket.cumsum()
b["cum_legal"] = g.legal.cumsum()
b["runs_pre"] = b.cum_runs - b.team_runs_ball
b["wkts_pre"] = b.cum_wkts - b.is_wicket.astype(int)
b["balls_rem_pre"] = (120 - (b.cum_legal - b.legal)).clip(lower=0)
b["balls_rem_post"] = (120 - b.cum_legal).clip(lower=0)

tot = b.groupby(["match_id", "innings"]).cum_runs.max().unstack()
tot.columns = ["s1", "s2"]
mt = m.merge(tot.reset_index(), on="match_id")
bat1 = b[b.innings == 1].groupby("match_id").batting_team_id.first().rename("bat1_team")
bat2 = b[b.innings == 2].groupby("match_id").batting_team_id.first().rename("bat2_team")
mt = mt.merge(bat1, on="match_id").merge(bat2, on="match_id")
mt["chase_won"] = (mt.win_team_id == mt.bat2_team).astype(int)
mt["target"] = np.round(mt.s1) + 1
# consistency correction of imputation noise: a winning chase cannot have a target above its final score,
# a failed chase cannot have a target at/below its final score.
mt.loc[(mt.chase_won == 1) & (mt.target > mt.s2), "target"] = np.floor(mt.s2)
mt.loc[(mt.chase_won == 0) & (mt.target <= mt.s2), "target"] = np.floor(mt.s2) + 1

# venue par (leave-one-match-out, shrunk) and chronological pre-match Elo (no look-ahead)
mt = mt.sort_values(["match_date", "match_id"]).reset_index(drop=True)
gm, K = mt.s1.mean(), 8
vs = mt.groupby("venue_id").s1.agg(["sum", "count"])
mt = mt.join(vs, on="venue_id")
mt["venue_par"] = ((mt["sum"] - mt.s1) + K * gm) / ((mt["count"] - 1) + K)
elo, e1, e2 = {}, [], []
for r in mt.itertuples():
    ra, rb = elo.get(r.bat1_team, 1500.0), elo.get(r.bat2_team, 1500.0)
    e1.append(ra)
    e2.append(rb)
    p = 1 / (1 + 10 ** ((rb - ra) / 400))
    s = 1 - r.chase_won
    elo[r.bat1_team] = ra + 20 * (s - p)
    elo[r.bat2_team] = rb - 20 * (s - p)
mt["elo_bat1"], mt["elo_bat2"] = e1, e2
mt.to_pickle(INTERIM / "matches_clean.pkl")

b = b.merge(mt[["match_id", "comp_type", "match_date", "venue_id", "venue_par", "target", "chase_won",
                "elo_bat1", "elo_bat2", "stage"]], on="match_id", how="left")
b["elo_diff"] = np.where(b.innings == 1, b.elo_bat1 - b.elo_bat2, b.elo_bat2 - b.elo_bat1)
b["bat_wins"] = np.where(b.innings == 1, 1 - b.chase_won, b.chase_won)
cols = ["match_id", "innings", "innings_ball_num", "overid", "over_ball_num", "batting_team_id", "bowling_team_id",
        "striker_id", "striker_name", "non_striker_id", "bowler_id", "bowler_name", "batting_type", "bowling_type",
        "pace_or_spin", "batting_order", "runs", "is_four", "is_six", "is_wicket", "dismissal_type",
        "dismissed_player_id", "et", "legal", "team_runs_ball", "runs_pre", "cum_runs", "wkts_pre", "cum_wkts",
        "balls_rem_pre", "balls_rem_post", "comp_type", "match_date", "venue_id", "venue_par", "target",
        "elo_diff", "bat_wins", "stage"]
b[cols].to_pickle(INTERIM / "deliveries.pkl")
print("deliveries kept:", len(b), "| matches kept:", b.match_id.nunique(), "|", b.groupby("comp_type").match_id.nunique().to_dict())
chk = mt[mt.chase_won == 1]
print("winning chases: median (final score - target) =", float((chk.s2 - chk.target).median()))
