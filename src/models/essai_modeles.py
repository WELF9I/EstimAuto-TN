"""Step 04.5: first run of the candidate models, most of them taken from the existing work (Step 02).

Every model is the SAME object structure:
    Pipeline([("prep", construire_preprocesseur()),          # 03.5, fitted on train only
              ("modele", TransformedTargetRegressor(model, log, exp))])   # learns log(price), predicts TND
fitted on train (4,647 listings) and scored on validation (1,549) in TND.

Hyperparameters are the library defaults (or one fixed, stated value when the default is unusable).
No tuning here: tuning, 5-fold CV and the single test score are Step 05.

Run from the repo root:  python src/models/essai_modeles.py
"""
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

from baselines import B0MedianeGlobale, B1MedianeMarqueAge
from commun import FIG_04, GRAINE, RES_04, TABLEAU, Rapport, charger, enregistrer_score, evaluer, ligne
from pipeline import avec_cible_log, construire_preprocesseur

out = Rapport()
X_tr, y_tr = charger("train")
X_va, y_va = charger("validation")

# (name, source of the idea, estimator)
CANDIDATS = [
    ("Régression linéaire", "[2][3] + cours", LinearRegression()),
    ("Ridge (α=1)", "[2] + cours L02", Ridge(alpha=1.0)),
    ("Lasso (α=0.001)", "[2][3]", Lasso(alpha=0.001, max_iter=20000)),
    ("KNN (k=5)", "cours", KNeighborsRegressor(n_neighbors=5)),
    ("Arbre de décision", "[3] + cours", DecisionTreeRegressor(random_state=GRAINE)),
    ("SVR (RBF)", "cours", SVR(kernel="rbf")),
    ("Random Forest", "[2][3]", RandomForestRegressor(n_estimators=300, random_state=GRAINE, n_jobs=-1)),
    ("Gradient Boosting (sklearn)", "[1]", GradientBoostingRegressor(random_state=GRAINE)),
    ("XGBoost", "[3] best", XGBRegressor(random_state=GRAINE, n_jobs=-1)),
    ("LightGBM", "[2] best", LGBMRegressor(random_state=GRAINE, n_jobs=-1, verbose=-1)),
]

out.section("04.5 Candidate models, default settings: fitted on train, scored on VALIDATION (TND)")
lignes = []
for nom, b in [("B0", B0MedianeGlobale()), ("B1", B1MedianeMarqueAge())]:
    b.fit(X_tr, y_tr)
    m = evaluer(y_va, b.predict(X_va))
    lignes.append({"modèle": nom, "source": "Step 01", **m, "train_MAE": evaluer(y_tr, b.predict(X_tr))["MAE"], "s": 0})
    out(ligne(nom, m))

modeles = {}
for nom, source, est in CANDIDATS:
    pipe = Pipeline([("prep", construire_preprocesseur()), ("modele", avec_cible_log(est))])
    t0 = time.perf_counter()
    pipe.fit(X_tr, y_tr)
    s = time.perf_counter() - t0
    m_va, m_tr = evaluer(y_va, pipe.predict(X_va)), evaluer(y_tr, pipe.predict(X_tr))
    modeles[nom] = pipe
    lignes.append({"modèle": nom, "source": source, **m_va, "train_MAE": m_tr["MAE"], "s": s})
    enregistrer_score(nom, "04.5", m_va, m_tr, s)
    out(ligne(nom, m_va) + f"   (train MAE {m_tr['MAE']:7,.0f}, fit {s:5.1f} s)")

t = pd.DataFrame(lignes)
mae_b1 = t.loc[t["modèle"] == "B1", "MAE"].item()
t["vs B1"] = t["MAE"] / mae_b1 - 1

out.section("Ranking by validation MAE (target from Step 01: MAE >= 30% below B1 and R² >= 0.80)")
out(f"  {'model':30} {'source':16} {'MAE':>8} {'vs B1':>7} {'MedAE':>8} {'RMSE':>8} {'R²':>6} {'MAPE':>6} {'train MAE':>10}")
for _, r in t.sort_values("MAE").iterrows():
    out(f"  {r['modèle']:30} {r['source']:16} {r['MAE']:8,.0f} {r['vs B1']:+7.0%} {r['MedAE']:8,.0f} {r['RMSE']:8,.0f}"
        f" {r['R2']:6.3f} {r['MAPE']:5.1f}% {r['train_MAE']:10,.0f}")

# ---- details worth explaining
out.section("Details")
lasso = modeles["Lasso (α=0.001)"].named_steps["modele"].regressor_
noms = modeles["Lasso (α=0.001)"].named_steps["prep"].get_feature_names_out()
out(f"  Lasso keeps {np.sum(lasso.coef_ != 0)} of {len(noms)} columns (the others get a coefficient of exactly 0:"
    " embedded feature selection [Ch02.1])")
lasso1 = Pipeline([("prep", construire_preprocesseur()), ("modele", avec_cible_log(Lasso(alpha=1.0)))]).fit(X_tr, y_tr)
p1 = lasso1.predict(X_va)
out(f"  Lasso with the library default α = 1.0: {np.sum(lasso1.named_steps['modele'].regressor_.coef_ != 0)} non-zero"
    f" coefficients, {len(np.unique(np.round(p1)))} distinct prediction(s) ({p1[0]:,.0f} TND) -> unusable, hence α = 0.001"
    f" (validation MAE {evaluer(y_va, p1)['MAE']:,.0f})")
for nom in ["Régression linéaire", "Ridge (α=1)"]:
    p = modeles[nom].predict(X_va)
    i = np.argmax(np.abs(y_va.to_numpy() - p))
    out(f"  {nom}: largest validation error on a {X_va.iloc[i]['marque']} {X_va.iloc[i]['modele']} "
        f"({X_va.iloc[i]['puissance_fiscale_cv']:.0f} CV): real {y_va.iloc[i]:,.0f} TND, predicted {p[i]:,.0f} TND")
for nom in ["Random Forest", "LightGBM"]:
    p = modeles[nom].predict(X_va)
    i = X_va.index[X_va["puissance_fiscale_cv"] == 60]
    if len(i):
        out(f"  {nom}: same Golf at 60 CV -> predicted {p[X_va.index.get_loc(i[0])]:,.0f} TND (real {y_va.loc[i[0]]:,.0f})")

# R² on the log scale too: what the models actually minimise
out("")
out("  R² in log(price) (what the models minimise) vs R² in TND (what the buyer sees):")
for nom in ["Régression linéaire", "Random Forest", "XGBoost", "LightGBM"]:
    p = modeles[nom].predict(X_va)
    r2log = 1 - np.sum((np.log(y_va) - np.log(p)) ** 2) / np.sum((np.log(y_va) - np.log(y_va).mean()) ** 2)
    out(f"    {nom:22} R² log {r2log:.3f}   R² TND {evaluer(y_va, p)['R2']:.3f}")

# validation errors where the price is above 300,000: a handful of listings weigh a lot in RMSE / R²
cher = y_va > 300000
p = modeles["LightGBM"].predict(X_va)
out(f"  {cher.sum()} validation listings above 300,000 TND carry {np.sum((y_va[cher] - p[cher]) ** 2) / np.sum((y_va - p) ** 2):.0%}"
    " of LightGBM's squared error (RMSE / R²) but only "
    f"{np.sum(np.abs(y_va[cher] - p[cher])) / np.sum(np.abs(y_va - p)):.0%} of its absolute error (MAE)")
out.ecrire(RES_04 / "04.5-modeles-candidats.txt")
t.to_csv(RES_04 / "04.5-modeles-candidats.csv", index=False, float_format="%.4f")

# ---- figure
t = t.sort_values("MAE", ascending=False)
fig, ax = plt.subplots(figsize=(9, 5))
couleurs = ["#999999" if m in ("B0", "B1") else "#2a6f97" for m in t["modèle"]]
ax.barh(t["modèle"], t["MAE"], color=couleurs)
for y_, v in enumerate(t["MAE"]):
    ax.text(v + 150, y_, f"{v:,.0f}", va="center", fontsize=8)
ax.axvline(mae_b1, color="#555555", ls="--", lw=1, label=f"B1 = {mae_b1:,.0f} TND")
ax.axvline(0.7 * mae_b1, color="#e07a1f", ls="--", lw=1, label=f"target: 30% below B1 = {0.7 * mae_b1:,.0f} TND")
ax.set(xlabel="validation MAE (TND), lower is better", title="04.5 First run of the candidate models (default settings)")
ax.set_xlim(0, t["MAE"].max() * 1.12)
ax.legend(fontsize=8, loc="upper right")
fig.tight_layout()
fig.savefig(FIG_04 / "04.5_comparaison_modeles.png", dpi=120)
print("written: reports/figures/04.5_comparaison_modeles.png")
