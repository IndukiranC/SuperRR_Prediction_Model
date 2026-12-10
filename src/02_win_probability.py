"""
Stage 2 - Learn (from the supplied data) how match states map to win probability, and what happens next.

 * Win-probability (WP) models: one for innings 1, one for chases, gradient-boosted trees trained on the
   post-delivery states of ALL matches in the data pack (IPL + T20I + the two other T20 events).
 * Outcome model: probability of dot/1/2/3/4/6/wicket/extra on the next delivery given the state.
 * Everything is OUT-OF-FOLD (5 folds, grouped by match) so no delivery is scored by a model that saw its match.
 * For every delivery we also score the WP of each hypothetical next state -> leverage and run-value of a state.
"""
import time
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import log_loss, brier_score_loss, roc_auc_score
from common import *
from model_utils import *

t0 = time.time()
d = pd.read_pickle(INTERIM / "deliveries.pkl").reset_index(drop=True)
mt = pd.read_pickle(INTERIM / "matches_clean.pkl")
is_ipl = (d.comp_type == "IPL").astype(float).values

# ------------------------------------------------------------------ states
inn = d.innings.values
common_kw = dict(venue_par=d.venue_par.values, elo_diff=d.elo_diff.values, is_ipl=is_ipl)
pre = make_features(inn, d.balls_rem_pre, d.wkts_pre, d.runs_pre, d.target, **common_kw)
post = make_features(inn, d.balls_rem_post, d.cum_wkts, d.cum_runs, d.target, **common_kw)
first = d.groupby(["match_id", "innings"]).cumcount().values == 0
init_idx = np.where(first)[0]                               # one initial state per innings
init = make_features(inn[init_idx], np.full(len(init_idx), 120), np.zeros(len(init_idx)), np.zeros(len(init_idx)),
                     d.target.values[init_idx], d.venue_par.values[init_idx], d.elo_diff.values[init_idx], is_ipl[init_idx])
y_post = d.bat_wins.values
tpost, _ = terminal_wp(post)

# ------------------------------------------------------------------ outcome labels
run_idx = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 4, 6: 5}
ocls = np.where(d.legal.values == 0, 7, np.where(d.is_wicket.values, 6, d.runs.map(run_idx).values)).astype(int)

# ------------------------------------------------------------------ folds
rng = np.random.default_rng(SEED)
mids = d.match_id.unique()
fold_of = dict(zip(mids, rng.permutation(len(mids)) % 5))
fold = d.match_id.map(fold_of).values

def fit_wp_model(X, y, which):
    return wp_pipeline(which).fit(eng(X, which)[WP_COLS[which]], y)


# ------------------------------------------------------------------ out-of-fold fitting / scoring
n = len(d)
wp_pre = np.full(n, np.nan)
wp_post = np.full(n, np.nan)
wp_hyp = np.full((n, 8), np.nan)
p_out = np.full((n, 8), np.nan)
wp_nowkt = np.full(n, np.nan)          # value if a wicket ball had *not* been a wicket (for run-outs etc.)
base_pred = np.full(n, np.nan)          # logistic-regression baseline predictions for comparison
init_wp = np.full(len(init_idx), np.nan)
oc_base = np.full(n, np.nan)

prev_idx = np.arange(n) - 1
prev_ok = ~first


def predict_states(models, df_states):
    out = np.full(len(df_states), np.nan)
    for which in (1, 2):
        mk = (df_states.inn.values == which)
        if mk.any():
            mdl = models[which]
            out[mk] = mdl.predict_proba(eng(df_states.loc[mk], which)[WP_COLS[which]])[:, 1]
    term, val = terminal_wp(df_states)
    out[term] = val[term]
    return out


for k in range(5):
    tk = time.time()
    tr = np.where(fold != k)[0]
    te = np.where(fold == k)[0]
    tri = np.where(fold[init_idx] != k)[0]
    models = {}
    for which in (1, 2):
        trm = tr[(inn[tr] == which) & ~tpost[tr]]
        trin = tri[inn[init_idx[tri]] == which]
        X = pd.concat([post.iloc[trm], init.iloc[trin]])
        y = np.concatenate([y_post[trm], y_post[init_idx[trin]]])
        models[which] = fit_wp_model(X, y, which)
        tem = te[inn[te] == which]
        cols = F1 if which == 1 else F2
        lr = make_pipeline(SimpleImputer(), StandardScaler(), LogisticRegression(C=1.0, max_iter=500)).fit(X[cols], y)
        base_pred[tem] = lr.predict_proba(post.iloc[tem][cols])[:, 1]
    wp_post[te] = predict_states(models, post.iloc[te])
    tei = np.where(fold[init_idx] == k)[0]
    init_wp[tei] = predict_states(models, init.iloc[tei])

    # outcome model (single multiclass model, innings as a feature, pre-delivery state)
    om = outcome_pipeline().fit(eng_all(pre.iloc[tr])[OUT_COLS], ocls[tr])
    p_out[te] = om.predict_proba(eng_all(pre.iloc[te])[OUT_COLS])
    oc_base[te] = np.bincount(ocls[tr], minlength=8)[ocls[te]] / len(tr)

    # hypothetical next states for every outcome
    for j in range(8):
        h = make_features(inn[te], np.maximum(d.balls_rem_pre.values[te] - OUT_BALL[j], 0), d.wkts_pre.values[te] + OUT_WKT[j],
                          d.runs_pre.values[te] + OUT_RUNS[j], d.target.values[te], d.venue_par.values[te],
                          d.elo_diff.values[te], is_ipl[te])
        wp_hyp[te, j] = predict_states(models, h)
    # wicket balls re-scored as if no wicket fell (runs as scored) -> used for run-outs etc.
    wk = te[d.is_wicket.values[te] == 1]
    h = make_features(inn[wk], d.balls_rem_post.values[wk], d.wkts_pre.values[wk], d.cum_runs.values[wk], d.target.values[wk],
                      d.venue_par.values[wk], d.elo_diff.values[wk], is_ipl[wk])
    wp_nowkt[wk] = predict_states(models, h)
    print(f"fold {k} done in {time.time() - tk:.0f}s", flush=True)

# initial-state WP per innings -> wp_pre
init_map = pd.Series(init_wp, index=init_idx)
wp_pre = np.where(first, init_map.reindex(np.arange(n)).values, np.roll(wp_post, 1))
wp_nowkt = np.where(d.is_wicket.values == 1, wp_nowkt, wp_post)

# ------------------------------------------------------------------ evaluation of the WP model
rows = []
mask_eval = ~tpost
for which in (1, 2):
    mk = mask_eval & (inn == which)
    for name, pr in (("Spline-logistic WP (out-of-fold)", wp_post), ("Plain logistic baseline", base_pred)):
        p = np.clip(pr[mk], 1e-4, 1 - 1e-4)
        rows.append(dict(innings=which, model=name, n_states=int(mk.sum()), logloss=log_loss(y_post[mk], p),
                         brier=brier_score_loss(y_post[mk], p), auc=roc_auc_score(y_post[mk], p)))
    p0 = y_post[mk].mean()
    rows.append(dict(innings=which, model="Base rate only", n_states=int(mk.sum()),
                     logloss=log_loss(y_post[mk], np.full(mk.sum(), p0)), brier=brier_score_loss(y_post[mk], np.full(mk.sum(), p0)), auc=0.5))
ev = pd.DataFrame(rows)
ev.to_csv(TABLES / "wp_model_evaluation.csv", index=False)
print(ev.round(4).to_string(index=False))

# temporal hold-out: train on matches before 2025-01-01, test on 2025-01-01 onwards
tmask = d.match_date.values < np.datetime64("2025-01-01")
rows = []
for which in (1, 2):
    trm = np.where(tmask & (inn == which) & ~tpost)[0]
    tem = np.where(~tmask & (inn == which) & ~tpost)[0]
    mdl = wp_pipeline(which).fit(eng(post.iloc[trm], which)[WP_COLS[which]], y_post[trm])
    p = np.clip(mdl.predict_proba(eng(post.iloc[tem], which)[WP_COLS[which]])[:, 1], 1e-4, 1 - 1e-4)
    rows.append(dict(innings=which, train_states=len(trm), test_states=len(tem), logloss=log_loss(y_post[tem], p),
                     brier=brier_score_loss(y_post[tem], p), auc=roc_auc_score(y_post[tem], p)))
pd.DataFrame(rows).to_csv(TABLES / "wp_model_temporal_holdout.csv", index=False)
print("temporal hold-out (train <2025, test 2025+):\n", pd.DataFrame(rows).round(4).to_string(index=False))

# calibration table
cal = pd.DataFrame({"p": wp_post[mask_eval], "y": y_post[mask_eval], "inn": inn[mask_eval]})
cal["bin"] = pd.cut(cal.p, np.linspace(0, 1, 11), include_lowest=True)
calt = cal.groupby(["inn", "bin"], observed=True).agg(n=("y", "size"), mean_pred=("p", "mean"), observed=("y", "mean")).reset_index()
calt.to_csv(TABLES / "wp_calibration.csv", index=False)

# outcome model quality (multiclass logloss, out-of-fold) vs marginal frequencies
pn = p_out / p_out.sum(1, keepdims=True)
oll = -np.log(np.clip(pn[np.arange(n), ocls], 1e-6, 1)).mean()
bll = -np.log(np.clip(oc_base, 1e-6, 1)).mean()
pd.DataFrame([dict(model="Outcome model (out-of-fold)", logloss=oll), dict(model="Marginal outcome frequencies", logloss=bll)]
             ).to_csv(TABLES / "outcome_model_evaluation.csv", index=False)
print(f"outcome model logloss {oll:.4f} vs marginal {bll:.4f}")

# ------------------------------------------------------------------ leverage & run value of each pre-delivery state
p_out = p_out / p_out.sum(1, keepdims=True)
dwp = np.abs(wp_hyp - wp_pre[:, None])
li_raw = (p_out * dwp).sum(1)                                   # expected |change in WP| on the next delivery
runs_vals = np.array([1, 2, 3, 4, 6.0])
dlt = wp_hyp[:, [1, 2, 3, 4, 5]] - wp_hyp[:, [0]]               # WP gain of r runs vs a dot (same ball used)
rho = (dlt * runs_vals).sum(1) / (runs_vals ** 2).sum()         # WP per run (slope through origin)
wk_cost = wp_hyp[:, 0] - wp_hyp[:, 6]                           # WP lost by a wicket vs a dot
state = pd.DataFrame({"row": np.arange(n), "match_id": d.match_id.values, "innings": inn, "wp_pre": wp_pre, "wp_post": wp_post,
                      "wp_nowkt": wp_nowkt, "li_raw": li_raw, "rho": rho, "wk_cost": wk_cost,
                      "fold": fold})
for j, nme in enumerate(OUTCOMES):
    state[f"wp_{nme}"] = wp_hyp[:, j]
    state[f"p_{nme}"] = p_out[:, j]
state.to_pickle(INTERIM / "state_values.pkl")
print("saved state_values.pkl", state.shape, f"| total {time.time() - t0:.0f}s")
print("mean leverage", li_raw.mean().round(4), "| mean WP per run", rho.mean().round(4), "| mean wicket cost (WP)", wk_cost.mean().round(3),
      "| wicket cost in runs ~", float(np.nanmedian(wk_cost / np.maximum(rho, 1e-3))).__round__(2))
