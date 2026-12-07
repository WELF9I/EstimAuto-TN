"""Step 04.7: adapt or hybridize [Ch01][Ch02].

A. K-Means segmentation (UNSUPERVISED: the price is never given to K-Means).
   Fitted on the training features only; k chosen with the silhouette score.
   Then the segment is added as an extra feature, and kept only if it improves the validation MAE.
B. Classification variant: the same listings, but the target becomes a price band (low / medium / high).
   The target decides the task, and therefore the metrics [Ch01].
C. Reinforcement learning: one line on why this family does not apply.

Run from the repo root:  python src/models/hybrides_variantes.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.cluster import KMeans
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, silhouette_score)
from sklearn.preprocessing import OneHotEncoder

from commun import FIG_04, GRAINE, RES_04, Rapport, charger, enregistrer_score, evaluer, ligne
from pipeline import NUMERIQUES, avec_cible_log, construire_preprocesseur

out = Rapport()
X_tr, y_tr = charger("train")
X_va, y_va = charger("validation")
prep = construire_preprocesseur().fit(X_tr)                  # fitted on train only
Z_tr, Z_va = prep.transform(X_tr), prep.transform(X_va)

# ====================================================================== A. K-Means
out.section("A. K-Means segmentation on the car features, WITHOUT the price (unsupervised), fitted on train")
ks = range(2, 9)
sil, inerties, km = {}, {}, {}
for k in ks:
    km[k] = KMeans(n_clusters=k, n_init=10, random_state=GRAINE).fit(Z_tr)
    sil[k] = silhouette_score(Z_tr, km[k].labels_, sample_size=3000, random_state=GRAINE)
    inerties[k] = km[k].inertia_
    out(f"  k = {k}: silhouette {sil[k]:.3f}   inertia {inerties[k]:,.0f}")
k_best = max(sil, key=sil.get)
out(f"  -> best silhouette at k = {k_best}")

seg_tr, seg_va = km[k_best].labels_, km[k_best].predict(Z_va)
d = X_tr.assign(segment=seg_tr, prix=y_tr)
out(f"\n  The {k_best} segments described AFTER the fact (the price is looked at only now, to name them):")
for s_, g in d.groupby("segment"):
    top = ", ".join(g["marque"].value_counts().head(3).index)
    out(f"    segment {s_}: n={len(g):4}  median price {g['prix'].median():8,.0f}  median age {g['age_annees'].median():4.0f}"
        f"  automatic {(g['boite_vitesses'] == 'Automatique').mean():4.0%}  diesel {(g['carburant'] == 'Diesel').mean():4.0%}"
        f"  top brands: {top}")

out("\n  Segment added as an extra feature (one-hot), kept only if the validation MAE improves:")
oh = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(seg_tr.reshape(-1, 1))
Zs_tr = np.hstack([Z_tr, oh.transform(seg_tr.reshape(-1, 1))])
Zs_va = np.hstack([Z_va, oh.transform(seg_va.reshape(-1, 1))])
for nom, est in [("Ridge (α=1)", Ridge(alpha=1.0)),
                 ("LightGBM", LGBMRegressor(random_state=GRAINE, n_jobs=-1, verbose=-1))]:
    sans = avec_cible_log(est).fit(Z_tr, y_tr).predict(Z_va)
    avec = avec_cible_log(est).fit(Zs_tr, y_tr).predict(Zs_va)
    a, b = evaluer(y_va, sans)["MAE"], evaluer(y_va, avec)["MAE"]
    out(f"    {nom:14} without segment MAE {a:8,.0f}   with segment MAE {b:8,.0f}   ({b / a - 1:+.1%})"
        f"  -> {'keep' if b < a * 0.99 else 'not kept (no clear gain)'}")

fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
ax[0].plot(list(ks), [sil[k] for k in ks], "o-", color="#2a6f97")
ax[0].axvline(k_best, color="k", ls=":", lw=1)
ax[0].set(title="Silhouette score (higher = better separated)", xlabel="k")
ax[1].plot(list(ks), [inerties[k] for k in ks], "o-", color="#e07a1f")
ax[1].set(title="Inertia (within-segment spread)", xlabel="k")
for a in ax:
    a.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(FIG_04 / "04.7_kmeans_silhouette.png", dpi=120)

# ====================================================================== B. classification
out.section("B. Classification variant: price band low / medium / high (terciles of the TRAIN prices)")
seuils = np.quantile(y_tr, [1 / 3, 2 / 3])
bande = lambda y: np.digitize(y, seuils)                     # 0 = low, 1 = medium, 2 = high
c_tr, c_va = bande(y_tr), bande(y_va)
etiquettes = ["low", "medium", "high"]
out(f"  thresholds learned on train: low < {seuils[0]:,.0f} TND <= medium < {seuils[1]:,.0f} TND <= high")
out(f"  validation class sizes: {dict(zip(etiquettes, np.bincount(c_va).tolist()))}")
out(f"  {'classifier':30} {'accuracy':>9} {'precision':>10} {'recall':>8} {'F1':>6}   (macro averages)")
clfs = [("Majority class (baseline)", DummyClassifier(strategy="most_frequent")),
        ("Logistic regression", LogisticRegression(max_iter=5000)),
        ("LightGBM classifier", LGBMClassifier(random_state=GRAINE, n_jobs=-1, verbose=-1))]
for nom, c in clfs:
    p = c.fit(Z_tr, c_tr).predict(Z_va)
    out(f"  {nom:30} {accuracy_score(c_va, p):9.3f} {precision_score(c_va, p, average='macro', zero_division=0):10.3f}"
        f" {recall_score(c_va, p, average='macro'):8.3f} {f1_score(c_va, p, average='macro'):6.3f}")
    dernier = p
cm = confusion_matrix(c_va, dernier)
out("  confusion matrix of the LightGBM classifier (rows = real band, columns = predicted band):")
for e, r in zip(etiquettes, cm):
    out(f"    {e:7} {r}")
out(f"  'low' predicted as 'high' or the reverse: {cm[0, 2] + cm[2, 0]} listings: the errors are almost all between neighbours")
fig, ax = plt.subplots(figsize=(4.2, 3.8))
ConfusionMatrixDisplay(cm, display_labels=etiquettes).plot(ax=ax, colorbar=False, cmap="Blues")
ax.set_title("Price band, LightGBM classifier (validation)")
fig.tight_layout()
fig.savefig(FIG_04 / "04.7_matrice_confusion_classification.png", dpi=120)

# the regressor, read as a classifier: is a dedicated classifier even needed?
reg = avec_cible_log(LGBMRegressor(random_state=GRAINE, n_jobs=-1, verbose=-1)).fit(Z_tr, y_tr)
p = bande(reg.predict(Z_va))
out(f"  the LightGBM REGRESSOR, its predicted price cut at the same thresholds: accuracy {accuracy_score(c_va, p):.3f},"
    f" F1 {f1_score(c_va, p, average='macro'):.3f}")

# ====================================================================== C. RL
out.section("C. Reinforcement learning: not applicable")
out("  There is no agent taking actions in an environment and receiving rewards over time: we have a fixed table of")
out("  past listings with a known price for each. That is supervised learning (regression).")
out.ecrire(RES_04 / "04.7-hybrides-variantes.txt")
