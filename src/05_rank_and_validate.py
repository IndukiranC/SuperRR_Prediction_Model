"""
Stage 5 - Final rankings + every reliability check we can run on this data.

Ranking score = Pressure Reliability Rating (PRR): the 10th percentile of the player's posterior pressure rating
(runs above expectation per 100 pressure deliveries, opposition-adjusted). "We are 90% sure the player is at least this
good under pressure". It rewards level AND certainty, so a hot 60-ball streak cannot beat a long, consistent record.
"""
import importlib.util, json
import numpy as np
import pandas as pd
from common import *

spec = importlib.util.spec_from_file_location("r4", str(ROOT / "src" / "04_ratings.py"))
r4 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r4)

MIN_BALLS, MIN_MATCHES = 60, 12
d = pd.read_pickle(INTERIM / "ball_values.pkl")
d = d[d.comp_type.isin(["IPL", "T20I"])].reset_index(drop=True)
teams = pd.read_csv(RAW / "teams.csv").drop_duplicates("team_id").set_index("team_id").team_name
lam = json.load(open(TABLES / "rating_model_params.json"))["lambda"]
bt = pd.read_pickle(INTERIM / "bat_ratings.pkl")
bw = pd.read_pickle(INTERIM / "bowl_ratings.pkl")
bat_draw = np.load(INTERIM / "bat_draws.npy")
bwl_draw = np.load(INTERIM / "bwl_draws.npy")
bat_ids = pd.read_pickle(INTERIM / "rating_fit.pkl")["bat"]
bwl_ids = pd.read_pickle(INTERIM / "rating_fit.pkl")["bwl"]

# ------------------------------------------------------------------ descriptive evidence per player
bname = d.drop_duplicates("striker_id", keep="last").set_index("striker_id").striker_name
wname = d.drop_duplicates("bowler_id", keep="last").set_index("bowler_id").bowler_name
last_bat_team = d.sort_values("match_date").drop_duplicates("striker_id", keep="last").set_index("striker_id").batting_team_id.map(teams)
last_bwl_team = d.sort_values("match_date").drop_duplicates("bowler_id", keep="last").set_index("bowler_id").bowling_team_id.map(teams)

B = d[d.is_wide == 0]
hb = B[B.H == 1]
ob = B[B.H == 0]
g = hb.groupby("striker_id")
bat_ev = pd.DataFrame({
    "pressure_balls": g.size(), "pressure_matches": g.match_id.nunique(), "pressure_runs": g.runs.sum(),
    "pressure_SR": 100 * g.runs.mean(), "pressure_dismissals": g.is_wicket.sum(),
    "pressure_balls_per_dismissal": g.size() / g.is_wicket.sum().replace(0, np.nan), "pressure_boundary_pct": 100 * g.bnd.mean(),
    "pressure_dot_pct": 100 * g["dot"].mean(), "raw_pressure_REI_per100": 100 * g.rei.mean()})
og = ob.groupby("striker_id")
bat_ev["usual_SR"] = 100 * og.runs.mean()
bat_ev["usual_balls"] = og.size()
bat_ev["raw_usual_REI_per100"] = 100 * og.rei.mean()
bat_ev["IPL_pressure_balls"] = hb[hb.comp_type == "IPL"].groupby("striker_id").size()
bat_ev["T20I_pressure_balls"] = hb[hb.comp_type == "T20I"].groupby("striker_id").size()

# per-appearance consistency: one appearance = a player's pressure deliveries in one match (>=4 balls)
ap = hb.groupby(["striker_id", "match_id"]).agg(n=("rei", "size"), s=("rei", "sum")).reset_index()
ap = ap[ap.n >= 4]
ap["per_ball"] = ap.s / ap.n
bat_ev["appearances"] = ap.groupby("striker_id").size()
bat_ev["pct_appearances_above_expectation"] = 100 * ap.groupby("striker_id").per_ball.apply(lambda x: (x > 0).mean())

Wd = d
hw = Wd[Wd.H == 1]
hw = hw.assign(runs_conceded=hw.runs + np.where(hw.et.isin(["wide", "Overstep", "other"]), 1, 0))
g = hw.groupby("bowler_id")
leg = hw[hw.legal == 1].groupby("bowler_id")
bwl_ev = pd.DataFrame({
    "pressure_balls": leg.size(), "pressure_matches": g.match_id.nunique(), "pressure_runs_conceded": g.runs_conceded.sum(),
    "pressure_economy": 6 * g.runs_conceded.sum() / leg.size(), "pressure_wickets": g.bowler_wkt.sum(),
    "pressure_balls_per_wicket": leg.size() / g.bowler_wkt.sum().replace(0, np.nan),
    "pressure_dot_pct": 100 * leg["dot"].mean(), "raw_pressure_REI_per100_against": 100 * g.rei.mean()})
ow = Wd[Wd.H == 0].assign(runs_conceded=lambda x: x.runs + np.where(x.et.isin(["wide", "Overstep", "other"]), 1, 0)).groupby("bowler_id")
bwl_ev["usual_economy"] = 6 * ow.runs_conceded.sum() / Wd[(Wd.H == 0) & (Wd.legal == 1)].groupby("bowler_id").size()
bwl_ev["usual_balls"] = Wd[(Wd.H == 0) & (Wd.legal == 1)].groupby("bowler_id").size()
hwl = hw[hw.legal == 1]
ap = hw.groupby(["bowler_id", "match_id"]).agg(n=("rei", "size"), s=("rei", "sum")).reset_index()
ap = ap[ap.n >= 4]
ap["per_ball"] = -ap.s / ap.n
bwl_ev["appearances"] = ap.groupby("bowler_id").size()
bwl_ev["pct_appearances_above_expectation"] = 100 * ap.groupby("bowler_id").per_ball.apply(lambda x: (x > 0).mean())


def finish(rt, ev, names, teamnames, draws, ids, role):
    t = rt.set_index("player_id").join(ev).join(names.rename("player")).join(teamnames.rename("team"))
    t["PRR_10th_pct"] = t.pressure_rating - 1.2816 * t.pressure_sd
    t["eligible"] = (t.pressure_balls >= MIN_BALLS) & (t.pressure_matches >= MIN_MATCHES)
    el_idx = np.where(t.loc[ids].eligible.values)[0]
    sub = draws[el_idx]
    ranks = (-sub).argsort(0).argsort(0)                       # 0 = best in each posterior draw
    elig_ids = ids[el_idx]
    pt = pd.DataFrame({"player_id": elig_ids, "P_top10": (ranks < 10).mean(1), "P_top3": (ranks < 3).mean(1),
                       "median_rank": np.median(ranks, 1) + 1}).set_index("player_id")
    t = t.join(pt)
    t = t.sort_values(["eligible", "PRR_10th_pct"], ascending=[False, False])
    t["rank"] = np.where(t.eligible, np.arange(1, len(t) + 1), np.nan)
    t["role"] = role
    return t


bat_t = finish(bt, bat_ev, bname, last_bat_team, bat_draw, bat_ids, "batter")
bwl_t = finish(bw, bwl_ev, wname, last_bwl_team, bwl_draw, bwl_ids, "bowler")
bat_t.to_csv(TABLES / "player_table_batters.csv")
bwl_t.to_csv(TABLES / "player_table_bowlers.csv")
print("eligible batters:", int(bat_t.eligible.sum()), "| eligible bowlers:", int(bwl_t.eligible.sum()))
cols_b = ["rank", "player", "team", "pressure_rating", "pressure_sd", "PRR_10th_pct", "usual_rate", "lift", "pressure_balls", "pressure_matches",
          "pressure_SR", "pressure_balls_per_dismissal", "usual_SR", "pct_appearances_above_expectation", "P_top10"]
cols_w = ["rank", "player", "team", "pressure_rating", "pressure_sd", "PRR_10th_pct", "usual_rate", "lift", "pressure_balls", "pressure_matches",
          "pressure_economy", "usual_economy", "pressure_balls_per_wicket", "pressure_dot_pct", "pct_appearances_above_expectation", "P_top10"]
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)
print("\nTOP 15 BATTERS\n", bat_t[bat_t.eligible].head(15)[cols_b].round(2).to_string())
print("\nTOP 15 BOWLERS\n", bwl_t[bwl_t.eligible].head(15)[cols_w].round(2).to_string())

# ------------------------------------------------------------------ sensitivity of the top-10 to definitions / data
def refit(press_col, df=None, lam_override=None):
    df = d if df is None else df
    res = r4.fit(df, press_col, lam=lam_override or lam, verbose=False)
    a, b = r4.player_table(res, df, press_col)
    return a, b, res


def elig_counts(df, col):
    x = df[df[col] == 1]
    nb = x[x.is_wide == 0].groupby("striker_id").size()
    nw = x[x.legal == 1].groupby("bowler_id").size()
    mb = x[x.is_wide == 0].groupby("striker_id").match_id.nunique()
    mw = x.groupby("bowler_id").match_id.nunique()
    return nb, nw, mb, mw


def top_list(tab, nb, mb, n=10, key="PRR"):
    t = tab.set_index("player_id").copy()
    t["PRR"] = t.pressure_rating - 1.2816 * t.pressure_sd
    t["ok"] = (nb.reindex(t.index).fillna(0) >= MIN_BALLS) & (mb.reindex(t.index).fillna(0) >= MIN_MATCHES)
    t = t[t.ok].sort_values("PRR", ascending=False)
    return list(t.index[:n]), t.PRR


base_b = list(bat_t[bat_t.eligible].index[:10])
base_w = list(bwl_t[bwl_t.eligible].index[:10])
variants = {"H_li125": "LI>=1.25 (looser)", "H_li200": "LI>=2.0 (stricter)", "H_late48": "last 8 overs only", "H_late72": "last 12 overs",
            "H_rule": "rule-based (no WP model)", "H_bal": "innings-balanced leverage"}
rows = []
for col, label in variants.items():
    a, b, _ = refit(col)
    nb, nw, mb, mw = elig_counts(d, col)
    lb, sb = top_list(a, nb, mb)
    lw, sw = top_list(b, nw, mw)
    rows.append(dict(variant=label, pressure_deliveries=int(d[col].sum()), batters_top10_overlap=len(set(lb) & set(base_b)),
                     bowlers_top10_overlap=len(set(lw) & set(base_w))))
# zero-lift (data-optimal) fit
a0 = pd.read_pickle(INTERIM / "bat_ratings_nolift.pkl")
b0 = pd.read_pickle(INTERIM / "bowl_ratings_nolift.pkl")
nb, nw, mb, mw = elig_counts(d, "H")
lb, _ = top_list(a0, nb, mb)
lw, _ = top_list(b0, nw, mw)
rows.append(dict(variant="zero pressure-lift (CV optimum)", pressure_deliveries=int(d.H.sum()), batters_top10_overlap=len(set(lb) & set(base_b)),
                 bowlers_top10_overlap=len(set(lw) & set(base_w))))
# IPL only / T20I only data
for comp in ["IPL", "T20I"]:
    sub = d[d.comp_type == comp].reset_index(drop=True)
    a, b, _ = refit("H", sub)
    nb, nw, mb, mw = elig_counts(sub, "H")
    mb_e, mw_e = (6 if comp == "T20I" else 6), 6
    t = a.set_index("player_id"); t["PRR"] = t.pressure_rating - 1.2816 * t.pressure_sd
    t = t[(nb.reindex(t.index).fillna(0) >= 40) & (mb.reindex(t.index).fillna(0) >= 6)].sort_values("PRR", ascending=False)
    t2 = b.set_index("player_id"); t2["PRR"] = t2.pressure_rating - 1.2816 * t2.pressure_sd
    t2 = t2[(nw.reindex(t2.index).fillna(0) >= 40) & (mw.reindex(t2.index).fillna(0) >= 6)].sort_values("PRR", ascending=False)
    rows.append(dict(variant=f"{comp} data only (looser eligibility)", pressure_deliveries=int(sub.H.sum()),
                     batters_top10_overlap=len(set(t.index[:10]) & set(base_b)), bowlers_top10_overlap=len(set(t2.index[:10]) & set(base_w))))
sens = pd.DataFrame(rows)
sens.to_csv(TABLES / "sensitivity_top10_overlap.csv", index=False)
print("\nSENSITIVITY (how many of the primary top-10 survive)\n", sens.to_string(index=False))

# ------------------------------------------------------------------ reliability 1: split-half by match
mids = d.match_id.unique()
rng = np.random.default_rng(7)
half = dict(zip(mids, rng.permutation(len(mids)) % 2))
d["half"] = d.match_id.map(half)
out = {}
for role in ["bat", "bowl"]:
    pass
ha = d[d.half == 0].reset_index(drop=True)
hb_ = d[d.half == 1].reset_index(drop=True)
ra = r4.fit(ha, "H", lam=lam, verbose=False)
rb = r4.fit(hb_, "H", lam=lam, verbose=False)
(ta_b, ta_w), (tb_b, tb_w) = r4.player_table(ra, ha), r4.player_table(rb, hb_)


def split_corr(ta, tb, d_a, d_b, who):
    xa = d_a[(d_a.H == 1) & (d_a.is_wide == 0)].groupby("striker_id").size() if who == "bat" else d_a[(d_a.H == 1) & (d_a.legal == 1)].groupby("bowler_id").size()
    xb = d_b[(d_b.H == 1) & (d_b.is_wide == 0)].groupby("striker_id").size() if who == "bat" else d_b[(d_b.H == 1) & (d_b.legal == 1)].groupby("bowler_id").size()
    m = ta.set_index("player_id").join(tb.set_index("player_id"), lsuffix="_a", rsuffix="_b", how="inner")
    keep = (xa.reindex(m.index).fillna(0) >= 20) & (xb.reindex(m.index).fillna(0) >= 20)
    m = m[keep]
    # raw (unshrunk) pressure means for comparison
    col = "striker_id" if who == "bat" else "bowler_id"
    sgn = 1 if who == "bat" else -1
    ra_ = sgn * d_a[(d_a.H == 1) & ((d_a.is_wide == 0) if who == "bat" else True)].groupby(col).rei.mean()
    rb_ = sgn * d_b[(d_b.H == 1) & ((d_b.is_wide == 0) if who == "bat" else True)].groupby(col).rei.mean()
    raw = pd.concat([ra_, rb_], axis=1, join="inner").loc[m.index]
    return dict(role=who, n_players=len(m),
                corr_shrunk_pressure_rating=float(np.corrcoef(m.pressure_rating_a, m.pressure_rating_b)[0, 1]),
                corr_raw_pressure_mean=float(np.corrcoef(raw.iloc[:, 0], raw.iloc[:, 1])[0, 1]),
                corr_usual_level=float(np.corrcoef(m.usual_rate_a, m.usual_rate_b)[0, 1]),
                corr_lift=float(np.corrcoef(m.lift_a, m.lift_b)[0, 1]))


sp_rows = [split_corr(ta_b, tb_b, ha, hb_, "bat"), split_corr(ta_w, tb_w, ha, hb_, "bowl")]
pd.DataFrame(sp_rows).to_csv(TABLES / "reliability_split_half.csv", index=False)
print("\nSPLIT-HALF RELIABILITY\n", pd.DataFrame(sp_rows).round(3).to_string(index=False))

# ------------------------------------------------------------------ reliability 2: out-of-time prediction
cut = pd.Timestamp("2025-01-01")
tr = d[d.match_date < cut].reset_index(drop=True)
te = d[d.match_date >= cut].reset_index(drop=True)
rt = r4.fit(tr, "H", lam=lam, verbose=False)
tb, tw = r4.player_table(rt, tr)
rows = []
for who, tab in (("bat", tb), ("bowl", tw)):
    col = "striker_id" if who == "bat" else "bowler_id"
    sgn = 1 if who == "bat" else -1
    tgt_df = te[(te.H == 1) & ((te.is_wide == 0) if who == "bat" else True)]
    tgt = sgn * tgt_df.groupby(col).rei.agg(["mean", "size"])
    tgt["size"] = tgt["size"].abs()
    tgt["mean"] = sgn * tgt["mean"] if False else tgt["mean"]
    tr_df = tr[(tr.H == 1) & ((tr.is_wide == 0) if who == "bat" else True)]
    raw_tr = (sgn * tr_df.groupby(col).rei.mean())
    raw_all_tr = sgn * tr[(tr.is_wide == 0) if who == "bat" else tr.index >= 0].groupby(col).rei.mean()
    m = tab.set_index("player_id")
    m["raw_pressure_train"] = raw_tr
    m["raw_all_train"] = raw_all_tr
    m = m.join(tgt.rename(columns={"mean": "test_mean", "size": "test_n"}), how="inner")
    m["train_n"] = (tr_df.groupby(col).size()).reindex(m.index).fillna(0)
    m = m[(m.test_n >= 25) & (m.train_n >= 20)].dropna(subset=["test_mean"])
    w = m.test_n.values
    y = m.test_mean.values
    league = np.average(y, weights=w)

    def wmse(pred):
        return float(np.average((y - pred) ** 2, weights=w))
    base = wmse(np.full(len(y), np.average(tr_df.rei * sgn)))
    rows.append(dict(role=who, n_players=len(m),
                     mse_league_average=base,
                     mse_raw_pressure_mean=wmse(m.raw_pressure_train.fillna(0).values),
                     mse_raw_all_deliveries_mean=wmse(m.raw_all_train.fillna(0).values),
                     mse_model_pressure_rating=wmse(m.pressure_rating.values / 100),
                     mse_model_usual_level_only=wmse(m.usual_rate.values / 100),
                     corr_model_vs_future=float(np.corrcoef(m.pressure_rating, y)[0, 1]),
                     corr_raw_pressure_vs_future=float(np.corrcoef(m.raw_pressure_train.fillna(0), y)[0, 1]),
                     corr_lift_vs_future_minus_usual=float(np.corrcoef(m.lift, y - m.usual_rate / 100)[0, 1])))
oot = pd.DataFrame(rows)
oot.to_csv(TABLES / "reliability_out_of_time.csv", index=False)
print("\nOUT-OF-TIME (train <2025, predict 2025+ pressure performance; lower MSE better)\n", oot.round(4).T.to_string())
