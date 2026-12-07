"""Step 04.8: the comparison redone on the 4 retained methods, one per model family.

    Linear Regression (linear)  |  Random Forest (bagging of trees)
    LightGBM (boosting)         |  SVR, RBF kernel (kernel methods / SVM)

Same protocol as 04.5 for every model:
    Pipeline([("prep", construire_preprocesseur()),      # 03.5, fitted on train only
              ("modele", avec_cible_log(model))])         # learns log(price), predicts TND
fitted on train (4,647 listings), scored on validation (1,549) in TND, default settings.

The comparison is then DOUBLE-CHECKED in six independent ways:
    A. data integrity (sizes, no listing shared by train and validation, 184 columns)
    B. the scores reproduce those of 04.5 exactly
    C. the metrics recomputed by hand in NumPy match sklearn's
    D. fitting a second time gives the same predictions (determinism)
    E. the ranking under other random seeds (Random Forest, LightGBM)
    F. is a gap between two models real?  paired bootstrap + Wilcoxon on the validation errors,
       and a second, independent estimate: 5-fold cross-validation INSIDE the training set

No tuning and no test set here: both are Step 05. test.csv is never opened (commun.charger refuses it).

Run from the repo root:  python src/models/comparaison_4_modeles.py
"""
import sys
import time
from itertools import combinations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from scipy.stats import wilcoxon
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.svm import SVR

from baselines import B0MedianeGlobale, B1MedianeMarqueAge
from commun import FIG_04, GRAINE, RES_04, TABLEAU, Rapport, charger, evaluer, ligne
from pipeline import avec_cible_log, construire_preprocesseur

out = Rapport()
X_tr, y_tr = charger("train")
X_va, y_va = charger("validation")
yv = y_va.to_numpy(float)


def estimateurs(graine: int = GRAINE) -> dict:
    """The 4 retained methods, with the SAME settings as in 04.5 (library defaults; RF with 300 trees)."""
    return {
        "Régression linéaire": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=300, random_state=graine, n_jobs=-1),
        "LightGBM": LGBMRegressor(random_state=graine, n_jobs=-1, verbose=-1),
        "SVR (RBF)": SVR(kernel="rbf"),
    }


FAMILLE = {"Régression linéaire": "linear", "Random Forest": "trees, bagging",
           "LightGBM": "trees, boosting", "SVR (RBF)": "kernel (SVM)"}
NOM_04_5 = {n: n for n in FAMILLE}          # same names as in resultats/scores_validation.csv


def pipeline_de(est) -> Pipeline:
    return Pipeline([("prep", construire_preprocesseur()), ("modele", avec_cible_log(est))])


controles = []                              # (label, passed)


def controle(label: str, ok: bool, detail: str = ""):
    controles.append((label, bool(ok)))
    out(f"  [{'PASS' if ok else 'FAIL'}] {label}" + (f"  ({detail})" if detail else ""))


# ====================================================================================================
out.section("04.8 The 4 retained methods: fitted on train, scored on VALIDATION (TND), default settings")
lignes, pred_va, pred_tr, pipes = [], {}, {}, {}
for nom, b in [("B0", B0MedianeGlobale()), ("B1", B1MedianeMarqueAge())]:
    b.fit(X_tr, y_tr)
    pred_va[nom], pred_tr[nom] = b.predict(X_va), b.predict(X_tr)
    m = evaluer(y_va, pred_va[nom])
    lignes.append({"modèle": nom, "famille": "baseline", **m, "train_MAE": evaluer(y_tr, pred_tr[nom])["MAE"], "s": 0.0})
    out(ligne(nom, m))

for nom, est in estimateurs().items():
    pipe = pipeline_de(est)
    t0 = time.perf_counter()
    pipe.fit(X_tr, y_tr)
    s = time.perf_counter() - t0
    pipes[nom], pred_va[nom], pred_tr[nom] = pipe, pipe.predict(X_va), pipe.predict(X_tr)
    m_va, m_tr = evaluer(y_va, pred_va[nom]), evaluer(y_tr, pred_tr[nom])
    lignes.append({"modèle": nom, "famille": FAMILLE[nom], **m_va, "train_MAE": m_tr["MAE"], "s": s})
    out(ligne(nom, m_va) + f"   (train MAE {m_tr['MAE']:7,.0f}, fit {s:5.1f} s)")

t = pd.DataFrame(lignes)
mae_b1 = t.loc[t["modèle"] == "B1", "MAE"].item()
cible = 0.7 * mae_b1
t["vs B1"] = t["MAE"] / mae_b1 - 1
MODELES = list(FAMILLE)


def r2_log(p) -> float:
    return 1 - np.sum((np.log(yv) - np.log(p)) ** 2) / np.sum((np.log(yv) - np.log(yv).mean()) ** 2)


t["R2_log"] = [r2_log(pred_va[n]) if n in MODELES else np.nan for n in t["modèle"]]
t["écart val-train"] = t["MAE"] - t["train_MAE"]

out.section(f"Ranking by validation MAE (target: MAE <= {cible:,.0f} TND = 30% below B1, and R² >= 0.80)")
out(f"  {'model':22} {'family':16} {'MAE':>8} {'vs B1':>7} {'MedAE':>8} {'RMSE':>8} {'R²':>6} {'R² log':>7} {'MAPE':>6}"
    f" {'train MAE':>10} {'val-train':>10}")
for _, r in t.sort_values("MAE").iterrows():
    rl = f"{r['R2_log']:7.3f}" if pd.notna(r["R2_log"]) else f"{'':7}"
    out(f"  {r['modèle']:22} {r['famille']:16} {r['MAE']:8,.0f} {r['vs B1']:+7.0%} {r['MedAE']:8,.0f} {r['RMSE']:8,.0f}"
        f" {r['R2']:6.3f} {rl} {r['MAPE']:5.1f}% {r['train_MAE']:10,.0f} {r['écart val-train']:10,.0f}")

out("")
out("  Best model per metric (among the 4):")
tm = t[t["modèle"].isin(MODELES)].set_index("modèle")
for met, sens in [("MAE", "min"), ("MedAE", "min"), ("MAPE", "min"), ("RMSE", "min"), ("R2", "max"), ("R2_log", "max")]:
    best = tm[met].idxmin() if sens == "min" else tm[met].idxmax()
    out(f"    {met:7} -> {best:22} ({tm.loc[best, met]:,.3f})")
out(f"  Reaches the MAE target ({cible:,.0f}): " + ", ".join(n for n in MODELES if tm.loc[n, "MAE"] <= cible)
    + f"   |   reaches R² >= 0.80: {', '.join(n for n in MODELES if tm.loc[n, 'R2'] >= 0.80) or 'none'}")

cher = yv > 300000
p = pred_va["LightGBM"]
out(f"  {cher.sum()} validation listings above 300,000 TND carry"
    f" {np.sum((yv[cher] - p[cher]) ** 2) / np.sum((yv - p) ** 2):.0%} of LightGBM's squared error but"
    f" {np.sum(np.abs(yv[cher] - p[cher])) / np.sum(np.abs(yv - p)):.0%} of its absolute error")

# ====================================================================================================
out.section("DOUBLE CHECK A: data integrity")
tr_ids, va_ids = set(X_tr["id"]), set(X_va["id"])
controle("train has 4,647 listings and validation 1,549", len(X_tr) == 4647 and len(X_va) == 1549, f"{len(X_tr)} / {len(X_va)}")
controle("no listing id is in both train and validation", not (tr_ids & va_ids), f"{len(tr_ids & va_ids)} shared")
controle("no missing or non-positive price", bool((y_tr > 0).all() and (y_va > 0).all() and y_tr.notna().all() and y_va.notna().all()))
ncol = pipes["LightGBM"].named_steps["prep"].transform(X_va).shape[1]
controle("the preprocessing gives 184 columns, with no missing value", ncol == 184
         and not np.isnan(pipes["LightGBM"].named_steps["prep"].transform(X_va)).any(), f"{ncol} columns")
controle("every prediction is finite and positive", all(np.isfinite(pred_va[n]).all() and (pred_va[n] > 0).all() for n in MODELES))
try:
    charger("test")
    refuse = False
except ValueError:
    refuse = True
controle("the loader refuses the test set (this script reads only train.csv and validation.csv)", refuse)

out.section("DOUBLE CHECK B: the scores reproduce those of 04.5 (resultats/scores_validation.csv)")
ancien = pd.read_csv(TABLEAU).set_index("modele")
for n in ["B0", "B1"] + MODELES:
    a = ancien.loc[NOM_04_5.get(n, n)]
    now = t.set_index("modèle").loc[n]
    d = max(abs(now["MAE"] - a["val_MAE"]), abs(now["RMSE"] - a["val_RMSE"]), abs(now["MedAE"] - a["val_MedAE"]))
    controle(f"{n}: MAE {now['MAE']:,.4f} vs 04.5 {a['val_MAE']:,.4f}", d < 0.01, f"largest gap on MAE/RMSE/MedAE {d:.2e} TND")

out.section("DOUBLE CHECK C: metrics recomputed by hand in NumPy (independent of sklearn.metrics)")
for n in MODELES:
    p, m = pred_va[n], evaluer(y_va, pred_va[n])
    r = yv - p                                              # residual R_i = y_i - f(x_i)
    main = {"MAE": np.mean(np.abs(r)), "MedAE": np.median(np.abs(r)), "RMSE": np.sqrt(np.mean(r ** 2)),
            "R2": 1 - np.sum(r ** 2) / np.sum((yv - yv.mean()) ** 2), "MAPE": 100 * np.mean(np.abs(r) / yv)}
    d = max(abs(main[k] - m[k]) for k in m)
    controle(f"{n}: 5 metrics identical", d < 1e-6, f"largest gap {d:.1e}")

out.section("DOUBLE CHECK D: determinism (a second, fresh fit gives the same validation predictions)")
for n, est in estimateurs().items():
    p2 = pipeline_de(est).fit(X_tr, y_tr).predict(X_va)
    d = np.max(np.abs(p2 - pred_va[n]))
    controle(f"{n}", d < 1e-6, f"largest prediction gap {d:.1e} TND")

out.section("DOUBLE CHECK E: other random seeds (only Random Forest and LightGBM use randomness)")
GRAINES = [0, 1, 2, 3, 4]
par_graine = {}
for n in ["Random Forest", "LightGBM"]:
    maes = [evaluer(y_va, pipeline_de(estimateurs(g)[n]).fit(X_tr, y_tr).predict(X_va))["MAE"] for g in GRAINES]
    par_graine[n] = maes
    out(f"  {n:22} MAE per seed {', '.join(f'{v:,.0f}' for v in maes)}   mean {np.mean(maes):,.0f} ± {np.std(maes):,.0f}"
        f"   (min {min(maes):,.0f}, max {max(maes):,.0f})")
out("  Régression linéaire and SVR have no random part: one value each. With its default settings (no row or")
out("  column sampling) LightGBM does not use its seed either, so its 5 values are identical.")
svr, lin = tm.loc["SVR (RBF)", "MAE"], tm.loc["Régression linéaire", "MAE"]
controle("SVR is below LightGBM and Random Forest for every seed",
         svr < min(par_graine["LightGBM"]) and svr < min(par_graine["Random Forest"]))
controle("LightGBM is below Random Forest for every seed", max(par_graine["LightGBM"]) < min(par_graine["Random Forest"]))
controle("Random Forest is below linear regression for every seed", max(par_graine["Random Forest"]) < lin)

# ----------------------------------------------------------------------------------------------------
out.section("DOUBLE CHECK F1: is a gap real? Paired bootstrap on the 1,549 validation listings (10,000 resamples)")
B = 10000
rng = np.random.default_rng(GRAINE)
idx = rng.integers(0, len(yv), size=(B, len(yv)))
abs_err = {n: np.abs(yv - pred_va[n]) for n in ["B1"] + MODELES}
boot = {n: abs_err[n][idx].mean(axis=1) for n in abs_err}
out("  95% interval of each validation MAE:")
for n in sorted(MODELES, key=lambda k: tm.loc[k, "MAE"]) + ["B1"]:
    lo, hi = np.percentile(boot[n], [2.5, 97.5])
    out(f"    {n:22} {abs_err[n].mean():8,.0f}   [{lo:8,.0f} ; {hi:8,.0f}]")
rang = np.argsort(np.column_stack([boot[n] for n in MODELES]), axis=1)[:, 0]
out("  Share of the resamples in which each model has the lowest MAE:")
for i, n in enumerate(MODELES):
    out(f"    {n:22} {np.mean(rang == i):6.1%}")
out("")
out(f"  {'pair (A vs B)':46} {'MAE A - MAE B':>14} {'95% interval':>22} {'A better in':>12} {'Wilcoxon p':>11}  verdict")
paires = []
ordre = sorted(MODELES, key=lambda k: tm.loc[k, "MAE"])
for a, b in combinations(ordre, 2):
    d = boot[a] - boot[b]
    lo, hi = np.percentile(d, [2.5, 97.5])
    pw = wilcoxon(abs_err[a], abs_err[b]).pvalue
    net = hi < 0 or lo > 0
    verdict = "clear gap" if net else "not separated"
    paires.append({"A": a, "B": b, "diff": abs_err[a].mean() - abs_err[b].mean(), "lo": lo, "hi": hi,
                   "A_meilleur": np.mean(d < 0), "wilcoxon_p": pw, "verdict": verdict})
    out(f"  {a + ' vs ' + b:46} {abs_err[a].mean() - abs_err[b].mean():14,.0f} {f'[{lo:,.0f} ; {hi:,.0f}]':>22}"
        f" {np.mean(d < 0):12.1%} {pw:11.2g}  {verdict}")
for n in MODELES:
    d = boot[n] - boot["B1"]
    controle(f"{n} beats B1 in every one of the 10,000 resamples", np.all(d < 0), f"worst case {d.max():,.0f} TND")

# ----------------------------------------------------------------------------------------------------
out.section("DOUBLE CHECK F2: second estimate, 5-fold cross-validation INSIDE the training set (validation not used)")
kf = KFold(n_splits=5, shuffle=True, random_state=GRAINE)
cv = {n: [] for n in ["B1"] + MODELES}
for i_tr, i_te in kf.split(X_tr):
    Xa, ya, Xb, yb = X_tr.iloc[i_tr], y_tr.iloc[i_tr], X_tr.iloc[i_te], y_tr.iloc[i_te]
    cv["B1"].append(evaluer(yb, B1MedianeMarqueAge().fit(Xa, ya).predict(Xb))["MAE"])
    for n, est in estimateurs().items():
        cv[n].append(evaluer(yb, pipeline_de(clone(est)).fit(Xa, ya).predict(Xb))["MAE"])
cvt = pd.DataFrame(cv)
out("  Same 5 folds for every model; preprocessing re-fitted on each training fold. MAE in TND.")
out(f"  {'model':22} " + " ".join(f"{'fold ' + str(i + 1):>8}" for i in range(5)) + f" {'mean':>9} {'± std':>8} {'vs B1':>7}")
for n in list(cvt.mean().sort_values().index):
    out(f"  {n:22} " + " ".join(f"{v:8,.0f}" for v in cvt[n]) + f" {cvt[n].mean():9,.0f} {cvt[n].std(ddof=0):8,.0f}"
        f" {cvt[n].mean() / cvt['B1'].mean() - 1:+7.0%}")
gagnant = cvt[MODELES].idxmin(axis=1)
out("  Folds won: " + ", ".join(f"{n} {int((gagnant == n).sum())}/5" for n in MODELES))
ordre_cv = list(cvt[MODELES].mean().sort_values().index)
out(f"  Order on validation : {' < '.join(ordre)}")
out(f"  Order in 5-fold CV  : {' < '.join(ordre_cv)}")
controle("the 4 models beat B1 in every fold", bool((cvt[MODELES].lt(cvt["B1"], axis=0)).all().all()))
controle("the cross-validation gives the same order as the validation set", ordre == ordre_cv)

# ====================================================================================================
out.section("Complexity curves of the retained models: train vs validation MAE (overfitting study on the 4 methods)")
out("  Linear regression has no complexity setting; its train/validation gap is in the ranking table above.")
COURBES = {
    "Random Forest": ("max_depth", [2, 4, 6, 8, 10, 14, 18, 24, 30],
                      lambda v: RandomForestRegressor(n_estimators=300, max_depth=v, random_state=GRAINE, n_jobs=-1)),
    "LightGBM": ("n_estimators", [10, 25, 50, 100, 200, 400, 800, 1600],
                 lambda v: LGBMRegressor(n_estimators=v, random_state=GRAINE, n_jobs=-1, verbose=-1)),
    "SVR (RBF)": ("C", [0.03, 0.1, 0.3, 1, 3, 10, 30, 100], lambda v: SVR(kernel="rbf", C=v)),
}
DEFAUT = {"Random Forest": None, "LightGBM": 100, "SVR (RBF)": 1}
courbes = {}
for n, (param, valeurs, fabrique) in COURBES.items():
    res = []
    for v in valeurs:
        pipe = pipeline_de(fabrique(v)).fit(X_tr, y_tr)
        res.append((v, evaluer(y_tr, pipe.predict(X_tr))["MAE"], evaluer(y_va, pipe.predict(X_va))["MAE"]))
    courbes[n] = res
    best = min(res, key=lambda r: r[2])
    out(f"  {n} — {param}:")
    for v, mtr, mva in res:
        marque = "  <- lowest validation MAE" if v == best[0] else ""
        marque += "  (library default)" if v == DEFAUT[n] else ""
        out(f"      {param} = {v:<7} train {mtr:8,.0f}   validation {mva:8,.0f}{marque}")
out("  These curves are a study, not a tuning: the settings are chosen in Step 05, by cross-validation.")

# ====================================================================================================
out.section("Summary of the double checks")
n_ok = sum(ok for _, ok in controles)
out(f"  {n_ok} / {len(controles)} checks passed")
for label, ok in controles:
    if not ok:
        out(f"  FAILED: {label}")
out.ecrire(RES_04 / "04.8-comparaison-4-modeles.txt")
t.to_csv(RES_04 / "04.8-comparaison-4-modeles.csv", index=False, float_format="%.4f")
pd.DataFrame(paires).to_csv(RES_04 / "04.8-paires-bootstrap.csv", index=False, float_format="%.4f")
cvt.to_csv(RES_04 / "04.8-cv5-train.csv", index=False, float_format="%.4f")

# ---- figure 1: the comparison
COUL = {"Régression linéaire": "#2a62c4", "Random Forest": "#3fae84", "LightGBM": "#177a53", "SVR (RBF)": "#6a48e0",
        "B0": "#999999", "B1": "#999999"}
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
ts = t.sort_values("MAE", ascending=False)
ax = axes[0]
ax.barh(ts["modèle"], ts["MAE"], color=[COUL[m] for m in ts["modèle"]])
for i, (n, v) in enumerate(zip(ts["modèle"], ts["MAE"])):
    hi = v
    if n in boot:
        lo, hi = np.percentile(boot[n], [2.5, 97.5])
        ax.plot([lo, hi], [i, i], color="black", lw=1.2)
    ax.text(hi + 350, i, f"{v:,.0f}", va="center", fontsize=8)
ax.axvline(cible, color="#e07a1f", ls="--", lw=1, label=f"target: 30% below B1 = {cible:,.0f} TND")
ax.set(xlabel="validation MAE (TND), lower is better; black line = 95% bootstrap interval",
       title="04.8 The 4 retained methods (default settings)")
ax.set_xlim(0, ts["MAE"].max() * 1.12)
ax.legend(fontsize=8, loc="lower right")
ax = axes[1]
pos = np.arange(len(ordre_cv))
ax.bar(pos, [cvt[n].mean() for n in ordre_cv], yerr=[cvt[n].std(ddof=0) for n in ordre_cv], capsize=5,
       color=[COUL[n] for n in ordre_cv])
for i, n in enumerate(ordre_cv):
    ax.scatter(np.full(5, i), cvt[n], color="black", s=10, zorder=3)
ax.axhline(cvt["B1"].mean(), color="#555555", ls="--", lw=1, label=f"B1 = {cvt['B1'].mean():,.0f} TND")
ax.set_xticks(pos, ordre_cv, fontsize=8)
ax.set(ylabel="MAE (TND): mean ± std, dots = the 5 folds", title="Cross-check: 5-fold CV inside train")
ax.set_ylim(0, cvt["B1"].mean() * 1.15)
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(FIG_04 / "04.8_comparaison_4_modeles.png", dpi=120)

# ---- figure 2: complexity curves
fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
for ax, (n, res) in zip(axes, courbes.items()):
    param = COURBES[n][0]
    xs = [r[0] for r in res]
    ax.plot(xs, [r[1] for r in res], "o-", color="#2a62c4", label="train")
    ax.plot(xs, [r[2] for r in res], "o-", color="#a8571a", label="validation")
    best = min(res, key=lambda r: r[2])
    ax.axvline(best[0], color="#177a53", ls=":", lw=1.2, label=f"best validation: {param} = {best[0]}")
    if n != "Random Forest":
        ax.set_xscale("log")
    ax.set(xlabel=param, ylabel="MAE (TND)", title=n)
    ax.legend(fontsize=8)
fig.suptitle("04.8 Train vs validation error against model complexity", fontsize=11)
fig.tight_layout()
fig.savefig(FIG_04 / "04.8_courbes_complexite.png", dpi=120)
print("written: reports/figures/04.8_comparaison_4_modeles.png, reports/figures/04.8_courbes_complexite.png")

sys.exit(0 if n_ok == len(controles) else 1)
