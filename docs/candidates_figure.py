"""Figure and numbers for the README section on further candidate matrices (Gaussian kernel, minimum spanning tree).
Simulated data only. Run: python docs/candidates_figure.py"""
import sys, os, json
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import gstarx_pw as g
from gstarx_pw.plotting import set_style, plot_links, OKABE_ITO as C

set_style()
OUT = os.path.join(ROOT, "docs", "figures")
d = g.simulate_price_panel(seed=2026)
Y, X, lat, lon = d["y"], d["X"], d["north_km"], d["east_km"]
B, Zhat = g.exogenous_stage(Y, X); M = g.annihilator(X)
cands = g.candidate_matrices(lat, lon, Z=Zhat, kind="euclidean")
rows = g.test_candidates(Zhat, cands, M, np.random.default_rng(5), B=199)
ctrl = g.test_candidates(Zhat, {"true W (control)": d["W_true"]}, M, np.random.default_rng(6), B=199)[0]
best = rows[0]["name"]
kappa, fit = g.select_kappa(Zhat, cands[best])
summary = dict(pvalues={r["name"]: r["p"] for r in rows}, wtot={r["name"]: r["W_tot"] for r in rows}, control_p=ctrl["p"],
               best=best, kappa=kappa, mae_prior=g.mae_offdiag(cands[best], d["W_true"]), mae_pw=g.mae_offdiag(fit["W"], d["W_true"]))

fig, ax = plt.subplots(1, 3, figsize=(13.5, 3.9), constrained_layout=True)
for a, (name, col, kk) in zip(ax[:2], [("Gaussian kernel", C[0], 2), ("minimum spanning tree", C[2], 4)]):
    plot_links(a, lat, lon, cands[name], k=kk, color=col, xlabel="east (km)", ylabel="north (km)")
    a.scatter(lon, lat, s=14, color="#333333", zorder=3)
    a.set_title(f"{name}: p = {summary['pvalues'][name]:.3f}"); a.set_aspect("equal", adjustable="datalim")
names = [r["name"] for r in rows] + ["true W (control)"]
pv = [r["p"] for r in rows] + [ctrl["p"]]
ax[2].barh(range(len(pv))[::-1], pv, color=[C[1]] * len(rows) + [C[2]])
ax[2].set_yticks(range(len(pv))[::-1]); ax[2].set_yticklabels(names, fontsize=8)
ax[2].axvline(0.05, color="black", ls="--", lw=1); ax[2].set_xlabel("bootstrap p-value"); ax[2].set_title("Wald test of every candidate")
fig.savefig(os.path.join(OUT, "candidate_matrices.png")); plt.close(fig)
json.dump(summary, open(os.path.join(OUT, "summary_candidates.json"), "w"), indent=1, default=float)
print(json.dumps(summary, indent=1, default=float))
