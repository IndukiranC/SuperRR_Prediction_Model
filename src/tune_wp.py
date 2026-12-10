"""Compare candidate win-probability model families with grouped (by match) 5-fold CV on this data."""
import numpy as np, pandas as pd, warnings, time
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, SplineTransformer, PolynomialFeatures
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import log_loss
from common import *
from model_utils import *
warnings.filterwarnings("ignore")

d = pd.read_pickle(INTERIM / "deliveries.pkl").reset_index(drop=True)
is_ipl = (d.comp_type == "IPL").astype(float).values
post = make_features(d.innings.values, d.balls_rem_post, d.cum_wkts, d.cum_runs, d.target, d.venue_par.values, d.elo_diff.values, is_ipl)
inn = d.innings.values
term, _ = terminal_wp(post)
y = d.bat_wins.values
rng = np.random.default_rng(SEED)
mids = d.match_id.unique()
fold = d.match_id.map(dict(zip(mids, rng.permutation(len(mids)) % 5))).values


def eng(df, which):
    x = df.copy()
    x["wk_x_bl"] = x.wkts * x.balls_rem / 10
    if which == 2:
        x["rrr_c"] = x.rrr.clip(0, 24)
        x["need_c"] = x.need.clip(0, 250)
        x["rrr_x_wk"] = x.rrr_c * x.wkts / 10
        x["need_per_ball"] = x.need_c / (x.balls_rem + 6)
        x["lg_need"] = np.log1p(x.need_c)
    else:
        x["runs_x_bl"] = x.runs * x.balls_rem / 120
    return x


def lr_spline(which, C):
    cols = (["balls_rem", "wkts", "rrr_c", "need_c", "rrr_x_wk", "need_per_ball", "lg_need", "wk_x_bl", "crr", "rrr_minus_crr",
             "venue_par", "elo_diff", "is_ipl"] if which == 2 else
            ["balls_rem", "wkts", "runs", "crr", "runs_vs_par", "venue_par", "elo_diff", "is_ipl", "wk_x_bl", "runs_x_bl"])
    spl = [c for c in cols if c in (["balls_rem", "rrr_c", "need_c", "wkts"] if which == 2 else ["balls_rem", "runs_vs_par", "wkts", "runs"])]
    ct = ColumnTransformer([("s", SplineTransformer(n_knots=5, degree=3, extrapolation="constant"), spl)], remainder="passthrough")
    return cols, make_pipeline(ColumnTransformer([("c", "passthrough", cols)]), SimpleImputer(), ct if False else
                               ColumnTransformer([("s", SplineTransformer(n_knots=5, degree=3, extrapolation="constant"),
                                                   [cols.index(c) for c in spl]),
                                                  ("p", "passthrough", [i for i, c in enumerate(cols) if c not in spl])]),
                               StandardScaler(), LogisticRegression(C=C, max_iter=2000))


cfg = {
    "LR basic": lambda w: (F1 if w == 1 else F2, make_pipeline(SimpleImputer(), StandardScaler(), LogisticRegression(C=1.0, max_iter=500))),
    "LR spline C=0.1": lambda w: lr_spline(w, 0.1),
    "LR spline C=0.02": lambda w: lr_spline(w, 0.02),
    "HGB tiny": lambda w: (F1 if w == 1 else F2, HGB(learning_rate=0.03, max_iter=120, max_leaf_nodes=6, min_samples_leaf=2000,
                                                     l2_regularization=50, max_bins=64, random_state=SEED)),
}
res = []
for name, mk in cfg.items():
    t0 = time.time()
    for which in (1, 2):
        pred = np.full(len(d), np.nan)
        for k in range(5):
            tr = np.where((fold != k) & (inn == which) & ~term)[0]
            te = np.where((fold == k) & (inn == which) & ~term)[0]
            cols, mdl = mk(which)
            X = eng(post, which)
            mdl.fit(X.iloc[tr][cols], y[tr])
            pred[te] = mdl.predict_proba(X.iloc[te][cols])[:, 1]
        sel = (inn == which) & ~term
        res.append(dict(model=name, innings=which, logloss=log_loss(y[sel], np.clip(pred[sel], 1e-4, 1 - 1e-4))))
    print(name, f"{time.time() - t0:.0f}s", [round(r["logloss"], 4) for r in res[-2:]], flush=True)
pd.DataFrame(res).to_csv(TABLES / "wp_model_selection.csv", index=False)
