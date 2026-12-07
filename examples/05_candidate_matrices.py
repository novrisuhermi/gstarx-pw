"""Testing several candidate weight matrices, including kernel and minimum-spanning-tree weights, on the SIMULATED
weekly price panel (26 generic cities), and using the best-supported candidate as the prior of GSTARX-PW."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
import gstarx_pw as g

d = g.simulate_price_panel(seed=2026)
Y, X, east, north = d["y"], d["X"], d["east_km"], d["north_km"]
B, Zhat = g.exogenous_stage(Y, X)                       # step 2: exogenous stage
M = g.annihilator(X)

cands = g.candidate_matrices(north, east, Z=Zhat, kind="euclidean")     # step 3: candidate matrices
rows = g.test_candidates(Zhat, cands, M, np.random.default_rng(5), B=199)   # step 4: test each of them
for r in rows:
    print(f"{r['name']:24s} W_tot = {r['W_tot']:8.1f}   bootstrap p = {r['p']:.3f}   {'rejected' if r['rejected'] else 'not rejected'}")
ctrl = g.test_candidates(Zhat, {"true W (control)": d["W_true"]}, M, np.random.default_rng(6), B=199)[0]
print(f"{ctrl['name']:24s} W_tot = {ctrl['W_tot']:8.1f}   bootstrap p = {ctrl['p']:.3f}")

best = rows[0]["name"]                                  # step 5: GSTARX-PW with the best-supported prior
kappa, fit = g.select_kappa(Zhat, cands[best])
print(f"prior = {best}; selected kappa = {kappa}; MAE of the weights: prior {g.mae_offdiag(cands[best], d['W_true']):.4f}, "
      f"GSTARX-PW {g.mae_offdiag(fit['W'], d['W_true']):.4f}")
