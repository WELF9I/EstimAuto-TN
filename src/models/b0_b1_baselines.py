"""Step 04.3: baselines B0 and B1, fitted on train, scored on validation [Ch01].

Run from the repo root:  python src/models/b0_b1_baselines.py
Writes reports/resultats/04.3-baselines.txt and the first rows of scores_validation.csv.
"""
import numpy as np
import pandas as pd

from baselines import NOMS_TRANCHES, B0MedianeGlobale, B1MedianeMarqueAge, tranche_age
from commun import RES_04, Rapport, charger, enregistrer_score, evaluer, ligne

out = Rapport()
X_tr, y_tr = charger("train")
X_va, y_va = charger("validation")

out.section("04.3 Baselines: fitted on train (4,647), scored on validation (1,549), errors in TND")
for nom, b in [("B0 global median", B0MedianeGlobale()), ("B1 median brand x age band", B1MedianeMarqueAge())]:
    b.fit(X_tr, y_tr)
    m_tr, m_va = evaluer(y_tr, b.predict(X_tr)), evaluer(y_va, b.predict(X_va))
    out(ligne(nom + " [train]", m_tr))
    out(ligne(nom + " [VALIDATION]", m_va))
    enregistrer_score(nom.split()[0], "04.3", m_va, m_tr)
    if nom.startswith("B0"):
        out(f"    B0 predicts {b.mediane_:,.0f} TND for every car")
    else:
        b1 = b
        b1.predict(X_va)
        niv = pd.Series(b1.niveau_).value_counts().reindex([0, 1, 2], fill_value=0)
        out(f"    B1 learned {len(b1.par_groupe_)} (brand, age band) medians and {len(b1.par_marque_)} brand medians "
            f"(groups of >= {b1.min_groupe} listings)")
        out(f"    validation listings answered by: their group {niv[0]} ({niv[0]/len(X_va):.0%}), "
            f"their brand {niv[1]} ({niv[1]/len(X_va):.0%}), the global median {niv[2]} ({niv[2]/len(X_va):.0%})")

out.section("B1 on validation, by age band (where is the rule of thumb weakest?)")
p = b1.predict(X_va)
d = pd.DataFrame({"tranche": tranche_age(X_va["age_annees"]).to_numpy(), "y": y_va.to_numpy(), "p": p})
for t in NOMS_TRANCHES:
    g = d[d["tranche"] == t]
    m = evaluer(g["y"], g["p"])
    out(f"  {t:>6} years  n={len(g):4}  median price {g['y'].median():8,.0f}  MAE {m['MAE']:8,.0f}  MAPE {m['MAPE']:5.1f}%")

out.section("Targets set in Step 01, measured against B1 on validation (the final check is on test, Step 05)")
mae_b1 = evaluer(y_va, p)["MAE"]
out(f"  B1 validation MAE = {mae_b1:,.0f} TND  ->  a model must reach MAE <= {0.7 * mae_b1:,.0f} TND (30% below B1)"
    f" and R² >= 0.80")
out.ecrire(RES_04 / "04.3-baselines.txt")
