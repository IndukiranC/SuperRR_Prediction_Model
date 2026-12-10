"""State features for the win-probability and outcome models."""
import numpy as np
import pandas as pd

OUTCOMES = ["dot", "1", "2", "3", "4", "6", "W", "E"]          # E = wide / no-ball style extra (ball not used up)
OUT_RUNS = np.array([0, 1, 2, 3, 4, 6, 0, 1.15])                # runs added to the batting total by each outcome
OUT_WKT = np.array([0, 0, 0, 0, 0, 0, 1, 0])
OUT_BALL = np.array([1, 1, 1, 1, 1, 1, 1, 0])                   # balls consumed

F1 = ["balls_rem", "wkts", "runs", "crr", "venue_par", "runs_vs_par", "elo_diff", "is_ipl"]
F2 = ["balls_rem", "wkts", "runs", "need", "rrr", "crr", "rrr_minus_crr", "venue_par", "target", "elo_diff", "is_ipl"]
FALL = ["inn", "balls_rem", "wkts", "runs", "need", "rrr", "crr", "rrr_minus_crr", "venue_par", "target",
        "runs_vs_par", "elo_diff", "is_ipl"]


def make_features(inn, balls_rem, wkts, runs, target, venue_par, elo_diff, is_ipl):
    """All arguments are equal-length numpy arrays describing a match state *after* some delivery."""
    inn = np.asarray(inn)
    balls_rem = np.asarray(balls_rem, float)
    runs = np.asarray(runs, float)
    wkts = np.asarray(wkts, float)
    used = 120 - balls_rem
    crr = runs * 6 / (used + 6.0)                                # lightly smoothed current run rate (runs / over)
    par_now = np.asarray(venue_par, float) * used / 120
    runs_vs_par = runs - par_now
    tgt = np.where(inn == 2, np.asarray(target, float), np.nan)
    need = tgt - runs
    rrr = np.where(inn == 2, np.where(balls_rem > 0, need * 6 / np.maximum(balls_rem, 1), np.where(need > 0, 99.0, 0.0)), np.nan)
    rrr = np.clip(rrr, -5, 60)
    df = pd.DataFrame({
        "inn": inn.astype(np.int8), "balls_rem": balls_rem.astype(np.float32), "wkts": wkts.astype(np.float32),
        "runs": runs.astype(np.float32), "need": need.astype(np.float32), "rrr": rrr.astype(np.float32),
        "crr": crr.astype(np.float32), "rrr_minus_crr": (rrr - crr).astype(np.float32),
        "venue_par": np.asarray(venue_par, np.float32), "target": tgt.astype(np.float32),
        "runs_vs_par": runs_vs_par.astype(np.float32), "elo_diff": np.asarray(elo_diff, np.float32),
        "is_ipl": np.asarray(is_ipl, np.float32)})
    return df


def terminal_wp(df):
    """Return (is_terminal, value) for chase states; innings-1 states are never terminal here."""
    chase = df.inn.values == 2
    won = chase & (df.need.values <= 0)
    lost = chase & ~won & ((df.wkts.values >= 10) | (df.balls_rem.values <= 0))
    return won | lost, won.astype(float)


# ---------------------------------------------------------------------------------------------------
# Model family chosen by grouped cross-validation on this data (see tune_wp.py / wp_model_selection.csv):
# smooth logistic regression with spline terms beat boosted trees (which over-fit: ~800 matches only).
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, SplineTransformer
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression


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


# NOTE: raw 'current run rate' style features were dropped on purpose: after 1-3 balls they swing wildly and made the
# model hugely (and wrongly) sensitive to single early deliveries, inflating early-innings leverage.
WP_COLS = {2: ["balls_rem", "wkts", "rrr_c", "need_c", "rrr_x_wk", "need_per_ball", "lg_need", "wk_x_bl",
               "venue_par", "elo_diff", "is_ipl"],
           1: ["balls_rem", "wkts", "runs", "runs_vs_par", "venue_par", "elo_diff", "is_ipl", "wk_x_bl", "runs_x_bl"]}
WP_SPL = {2: ["balls_rem", "rrr_c", "need_c", "wkts"], 1: ["balls_rem", "runs_vs_par", "wkts", "runs"]}


def wp_pipeline(which, C=0.02):
    cols, spl = WP_COLS[which], WP_SPL[which]
    ct = ColumnTransformer([("s", SplineTransformer(n_knots=5, degree=3, extrapolation="constant"), [cols.index(c) for c in spl]),
                            ("p", "passthrough", [i for i, c in enumerate(cols) if c not in spl])])
    return make_pipeline(SimpleImputer(), ct, StandardScaler(), LogisticRegression(C=C, max_iter=3000))


OUT_COLS = ["inn", "balls_rem", "wkts", "runs", "rrr_c", "need_c", "venue_par", "runs_vs_par", "is_ipl", "elo_diff", "wk_x_bl"]


def outcome_pipeline(C=0.05):
    ct = ColumnTransformer([("s", SplineTransformer(n_knots=5, degree=3, extrapolation="constant"), [1, 2, 3, 4, 5, 7]),
                            ("p", "passthrough", [0, 6, 8, 9, 10])])
    return make_pipeline(SimpleImputer(strategy="constant", fill_value=0.0), ct, StandardScaler(),
                         LogisticRegression(C=C, max_iter=3000))


def eng_all(df):
    x = df.copy()
    x["wk_x_bl"] = x.wkts * x.balls_rem / 10
    x["rrr_c"] = x.rrr.clip(0, 24).fillna(0)
    x["need_c"] = x.need.clip(0, 250).fillna(0)
    return x
