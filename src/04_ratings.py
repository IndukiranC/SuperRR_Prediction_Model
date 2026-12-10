"""
Stage 4 - Rate every batter and bowler under pressure, adjusting for who they faced and shrinking small samples.

Model (one delivery = one row, outcome = REI in runs from the batting side's view):

    REI = intercept + beta_H*H + beta_T20I*T20I + beta_inn2*inn2
          + [ b_i + c_i*H ]            (striker i:  usual level + pressure lift)
          - [ w_j + d_j*H ]            (bowler j:   usual level + pressure lift)  + noise

  b_i, w_j  = usual (ordinary-situation) impact in runs per delivery
  c_i, d_j  = how much the player's impact changes when the situation is HIGH PRESSURE   <-- 'vs usual performance'
  Pressure rating  P_i = b_i + c_i   (batter)    P_j = w_j + d_j   (bowler: runs saved per ball, +ve = good)

All player effects are random effects (ridge / BLUP): a player with little pressure data is pulled to the league
average, and the *lift* c_i, d_j is pulled to ZERO i.e. to the player's own usual level. Because bowlers are in the same
equation, a batter's numbers are automatically adjusted for the quality of bowlers faced (and vice-versa), and IPL / T20I
players are linked through everyone who appears in both. Penalty strengths are chosen by match-grouped cross-validation on
held-out HIGH-PRESSURE deliveries. Posterior uncertainty comes from the same model.
"""
import sys, json, time
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from common import *


def build(df, press_col="H"):
    bat = df.loc[df.is_wide == 0, "striker_id"].unique()
    bwl = df.bowler_id.unique()
    bi = {p: i for i, p in enumerate(bat)}
    wi = {p: i for i, p in enumerate(bwl)}
    nb, nw = len(bat), len(bwl)
    n = len(df)
    H = df[press_col].values.astype(float)
    rows = np.arange(n)
    isb = (df.is_wide.values == 0)
    sid = df.striker_id.map(bi).values
    bid = df.bowler_id.map(wi).values
    parts = []
    parts.append(sp.csr_matrix((np.ones(isb.sum()), (rows[isb], sid[isb].astype(int))), shape=(n, nb)))                       # b
    mk = isb & (H == 1)
    parts.append(sp.csr_matrix((np.ones(mk.sum()), (rows[mk], sid[mk].astype(int))), shape=(n, nb)))                          # c
    parts.append(sp.csr_matrix((-np.ones(n), (rows, bid.astype(int))), shape=(n, nw)))                                       # w
    mk = H == 1
    parts.append(sp.csr_matrix((-np.ones(mk.sum()), (rows[mk], bid[mk].astype(int))), shape=(n, nw)))                         # d
    fixed = np.column_stack([np.ones(n), H, (df.comp_type.values == "T20I").astype(float), (df.innings.values == 2).astype(float)])
    parts.append(sp.csr_matrix(fixed))
    X = sp.hstack(parts).tocsr()
    sl = {"b": slice(0, nb), "c": slice(nb, 2 * nb), "w": slice(2 * nb, 2 * nb + nw),
          "d": slice(2 * nb + nw, 2 * nb + 2 * nw), "fx": slice(2 * nb + 2 * nw, 2 * nb + 2 * nw + 4)}
    return X, sl, bat, bwl


def penalty(sl, lam, p):
    v = np.full(p, 1e-6)
    for k in "bcwd":
        v[sl[k]] = lam[k]
    return v


def cv_lambda(X, y, wts, is_h, folds, sl, grid, K=3, passes=2, start=None, verbose=True):
    p = X.shape[1]
    Xw = sp.diags(np.sqrt(wts)) @ X
    yw = np.sqrt(wts) * y
    full_xtx = (Xw.T @ Xw).toarray()
    full_xty = Xw.T @ yw
    parts = []
    for k in range(K):
        te = folds == k
        Xt = Xw[te]
        parts.append(((Xt.T @ Xt).toarray(), Xt.T @ yw[te], te))
    lam = dict(start or {"b": 1000, "c": 3000, "w": 1000, "d": 3000})

    def score(lm, evalmask):
        sse, n = 0.0, 0
        pen = penalty(sl, lm, p)
        for xtx_f, xty_f, te in parts:
            A = full_xtx - xtx_f
            A[np.diag_indices(p)] += pen
            beta = cho_solve(cho_factor(A, check_finite=False), full_xty - xty_f, check_finite=False)
            m = te & evalmask
            r = y[m] - X[m] @ beta
            sse += float((wts[m] * r * r).sum())
            n += int(m.sum())
        return sse / n

    allrows = np.ones(len(y), bool)
    best = None
    # usual-level penalties (b, w) are informed by ALL deliveries; pressure-lift penalties (c, d) by HIGH-pressure ones
    for ps in range(passes):
        for k in "bwcd":
            em = allrows if k in "bw" else is_h
            cur = score(lam, em)
            for g in grid:
                if g == lam[k]:
                    continue
                trial = {**lam, k: g}
                sc = score(trial, em)
                if sc < cur - 1e-7:
                    cur, lam = sc, trial
            best = cur
        if verbose:
            print(f"  pass {ps + 1}: lambda={lam} held-out pressure MSE={best:.5f}", flush=True)
    return lam, best


def fit(df, press_col="H", lam=None, folds_seed=SEED, verbose=True, draws=0):
    X, sl, bat, bwl = build(df, press_col)
    y = df.rei.values
    is_h = df[press_col].values == 1
    sd_h = y[is_h].std()
    sd_o = y[~is_h].std()
    wts = np.where(is_h, 1.0, (sd_h / sd_o) ** 2)              # heteroskedasticity: noisier ordinary rows get less weight
    mids = df.match_id.unique()
    rng = np.random.default_rng(folds_seed)
    fmap = dict(zip(mids, rng.permutation(len(mids)) % 3))
    folds = df.match_id.map(fmap).values
    if lam is None:
        grid = [100, 250, 600, 1500, 4000, 10000, 30000, 100000]
        lam, cvmse = cv_lambda(X, y, wts, is_h, folds, sl, grid, verbose=verbose)
    p = X.shape[1]
    Xw = sp.diags(np.sqrt(wts)) @ X
    A = (Xw.T @ Xw).toarray()
    A[np.diag_indices(p)] += penalty(sl, lam, p)
    beta = cho_solve(cho_factor(A, check_finite=False), Xw.T @ (np.sqrt(wts) * y), check_finite=False)
    resid = y - X @ beta
    sig2 = float((wts[is_h] * resid[is_h] ** 2).mean())
    Ainv = np.linalg.inv(A) * sig2
    out = dict(beta=beta, Ainv=Ainv, sl=sl, bat=bat, bwl=bwl, lam=lam, sig2=sig2, A=A)
    return out


def player_table(res, df, press_col="H"):
    sl, beta, C = res["sl"], res["beta"], res["Ainv"]
    nb, nw = len(res["bat"]), len(res["bwl"])
    ib, ic = np.arange(sl["b"].start, sl["b"].stop), np.arange(sl["c"].start, sl["c"].stop)
    iw, idd = np.arange(sl["w"].start, sl["w"].stop), np.arange(sl["d"].start, sl["d"].stop)

    def block(i1, i2):
        mean = beta[i1] + beta[i2]
        var = np.diag(C)[i1] + np.diag(C)[i2] + 2 * C[i1, i2]
        return mean, np.sqrt(np.maximum(var, 1e-12))
    pb, sb = block(ib, ic)
    pw, sw = block(iw, idd)
    bt = pd.DataFrame({"player_id": res["bat"], "usual_rate": beta[ib] * 100, "lift": beta[ic] * 100, "lift_sd": np.sqrt(np.diag(C)[ic]) * 100,
                       "pressure_rating": pb * 100, "pressure_sd": sb * 100})
    bw = pd.DataFrame({"player_id": res["bwl"], "usual_rate": beta[iw] * 100, "lift": beta[idd] * 100, "lift_sd": np.sqrt(np.diag(C)[idd]) * 100,
                       "pressure_rating": pw * 100, "pressure_sd": sw * 100})
    return bt, bw


if __name__ == "__main__":
    t0 = time.time()
    d = pd.read_pickle(INTERIM / "ball_values.pkl")
    d = d[d.comp_type.isin(["IPL", "T20I"])].reset_index(drop=True)
    print("rows", len(d), "| high-pressure rows", int(d.H.sum()), "| batters", d.striker_id.nunique(), "| bowlers", d.bowler_id.nunique())
    res_cv = fit(d, "H")
    print("CV-selected penalties:", res_cv["lam"])
    # Held-out pressure MSE keeps improving as the pressure-lift penalty grows (7.3574 @1000 -> 7.3534 @inf: a 0.05% spread),
    # i.e. individual lift is statistically undetectable. For the PRIMARY rating we still let pressure data speak through a
    # weak-but-nonzero lift (prior sd ~3.5 runs/100 balls, penalty 6000: within 0.01% of the best held-out error); the
    # zero-lift fit is kept as a sensitivity analysis.
    LIFT = 6000
    lam_main = {**res_cv["lam"], "c": LIFT, "d": LIFT}
    res = fit(d, "H", lam=lam_main)
    bt0, bw0 = player_table(res_cv, d)
    bt0.to_pickle(INTERIM / "bat_ratings_nolift.pkl"); bw0.to_pickle(INTERIM / "bowl_ratings_nolift.pkl")
    print("selected penalties:", res["lam"], "| residual var (pressure rows)", round(res["sig2"], 3), f"| {time.time() - t0:.0f}s")
    json.dump({"lambda": res["lam"], "sigma2": res["sig2"], "fixed_effects": dict(zip(["intercept", "H", "T20I", "inn2"], map(float, res["beta"][res["sl"]["fx"]])))},
              open(TABLES / "rating_model_params.json", "w"), indent=1)
    bt, bw = player_table(res, d)
    bt.to_pickle(INTERIM / "bat_ratings.pkl")
    bw.to_pickle(INTERIM / "bowl_ratings.pkl")
    np.save(INTERIM / "post_cov_diag.npy", np.diag(res["Ainv"]))
    pd.to_pickle({k: res[k] for k in ["beta", "sl", "bat", "bwl", "lam", "sig2"]}, INTERIM / "rating_fit.pkl")
    # posterior draws for rank-probabilities
    L = np.linalg.cholesky(res["A"])
    rng = np.random.default_rng(SEED)
    nd = 1500
    Z = rng.standard_normal((res["A"].shape[0], nd))
    draws = res["beta"][:, None] + np.sqrt(res["sig2"]) * solve_triangular(L.T, Z, lower=False)
    sl = res["sl"]
    bat_draw = (draws[sl["b"]] + draws[sl["c"]]) * 100
    bwl_draw = (draws[sl["w"]] + draws[sl["d"]]) * 100
    np.save(INTERIM / "bat_draws.npy", bat_draw.astype(np.float32))
    np.save(INTERIM / "bwl_draws.npy", bwl_draw.astype(np.float32))
    print("done", f"{time.time() - t0:.0f}s")
    print(bt.describe().round(2))
    print(bw.describe().round(2))
