"""Step 04.6: overfitting study, "the training score rewards memory" [Ch02].

For three complexity knobs we plot the training error and the validation error (MAE in TND):
  1. Decision tree, max_depth 1 -> 25            (full 03.5 Pipeline, target log(price))
  2. KNN, k from 50 down to 1                    (full 03.5 Pipeline, target log(price))
  3. Polynomial degree 1 -> 12 on the age alone  (the course's own polynomial experiment), learned on
     30 training listings drawn at random (fixed seed), as in the course where few points are fitted.
     This panel fits the price directly (no log): exp() of an exploding polynomial overflows.
     The same curve on all 4,647 listings is printed too: with that much data one variable cannot be memorized.
The right complexity is the minimum of the VALIDATION curve; the training curve keeps falling.

Run from the repo root:  python src/models/surapprentissage.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.tree import DecisionTreeRegressor

from commun import FIG_04, GRAINE, RES_04, Rapport, charger, evaluer
from pipeline import avec_cible_log, construire_preprocesseur

out = Rapport()
X_tr, y_tr = charger("train")
X_va, y_va = charger("validation")

# the preprocessing is fitted once on train and reused: identical to refitting it inside each model
prep = construire_preprocesseur().fit(X_tr)
Z_tr, Z_va = prep.transform(X_tr), prep.transform(X_va)


def courbe(fabrique, valeurs, Ztr=Z_tr, Zva=Z_va, log=True):
    tr, va = [], []
    for v in valeurs:
        m = (avec_cible_log(fabrique(v)) if log else fabrique(v)).fit(Ztr, y_tr)
        tr.append(evaluer(y_tr, m.predict(Ztr))["MAE"])
        va.append(evaluer(y_va, m.predict(Zva))["MAE"])
    return np.array(tr), np.array(va)


etudes = []
prof = np.arange(1, 26)
etudes.append(("Decision tree: max_depth", prof, *courbe(lambda d: DecisionTreeRegressor(max_depth=d, random_state=GRAINE), prof),
               "max_depth (more = more complex)"))
ks = np.array([1, 2, 3, 4, 5, 7, 10, 15, 20, 30, 40, 50])
etudes.append(("KNN: number of neighbours k", ks, *courbe(lambda k: KNeighborsRegressor(n_neighbors=k), ks),
               "k (fewer = more complex)"))
deg = np.arange(1, 13)
A_tr, A_va = X_tr[["age_annees"]].to_numpy(float), X_va[["age_annees"]].to_numpy(float)
poly = lambda g: make_pipeline(StandardScaler(), PolynomialFeatures(g), LinearRegression())
y_complet = y_tr
echantillon = np.random.default_rng(GRAINE).choice(len(X_tr), 30, replace=False)
y_tr = y_complet.iloc[echantillon]
etudes.append(("Polynomial of the age, 30 training listings", deg, *courbe(poly, deg, A_tr[echantillon], A_va, log=False),
               "polynomial degree (more = more complex)"))
y_tr = y_complet
poly_complet = courbe(poly, deg, A_tr, A_va, log=False)

out.section("04.6 Overfitting study: MAE in TND, train vs validation")
for titre, v, tr, va, _ in etudes:
    i = int(np.argmin(va))
    out(f"\n  {titre}")
    out(f"  {'value':>6} {'train MAE':>11} {'valid. MAE':>11} {'gap':>9}")
    for x, a, b in zip(v, tr, va):
        out(f"  {x:>6} {a:11,.0f} {b:11,.0f} {b - a:9,.0f}" + ("   <- best on validation" if x == v[i] else ""))
    out(f"  -> best value {v[i]} (validation MAE {va[i]:,.0f}); the most complex setting has train MAE {tr[-1] if titre.startswith(('Dec', 'Pol')) else tr[0]:,.0f}"
        f" but validation MAE {va[-1] if titre.startswith(('Dec', 'Pol')) else va[0]:,.0f}")
out("\n  Same polynomial on ALL 4,647 training listings (no overfitting: too much data for one variable)")
out(f"  {'degree':>6} {'train MAE':>11} {'valid. MAE':>11}")
for x, a, b in zip(deg, *poly_complet):
    out(f"  {x:>6} {a:11,.0f} {b:11,.0f}")
out.ecrire(RES_04 / "04.6-surapprentissage.txt")

fig, axes = plt.subplots(1, 3, figsize=(14, 4))
for ax, (titre, v, tr, va, xl) in zip(axes, etudes):
    ax.plot(v, tr, "o-", ms=3, color="#2a6f97", label="training error")
    ax.plot(v, va, "o-", ms=3, color="#e07a1f", label="validation error")
    i = int(np.argmin(va))
    ax.axvline(v[i], color="k", ls=":", lw=1)
    ax.annotate(f"best: {v[i]}\n{va[i]:,.0f} TND", (v[i], va[i]), xytext=(8, 25), textcoords="offset points", fontsize=8)
    ax.set(title=titre, xlabel=xl, ylabel="MAE (TND)")
    if titre.startswith("Polynomial"):
        ax.set_yscale("log")                           # the high degrees explode outside the 30 ages seen
    if titre.startswith("KNN"):
        ax.invert_xaxis()                              # complexity grows to the right in all three panels
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
fig.suptitle("Training error keeps falling; validation error falls then rises: overfitting [Ch02]")
fig.tight_layout()
fig.savefig(FIG_04 / "04.6_courbes_surapprentissage.png", dpi=120)
print("written: reports/figures/04.6_courbes_surapprentissage.png")
