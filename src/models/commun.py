"""Shared helpers for Step 04 / 05: loading the split, the metrics (P), printing results.

Metrics are always computed in TND on data the model has NOT been trained on [Ch01][Ch02].
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (mean_absolute_error, mean_absolute_percentage_error, median_absolute_error,
                             r2_score, root_mean_squared_error)

RACINE = Path(__file__).resolve().parents[2]
SPLIT = RACINE / "data/clean/split"
DOSSIER_04 = RACINE / "reports"
FIG_04 = DOSSIER_04 / "figures"
RES_04 = DOSSIER_04 / "resultats"
GRAINE = 0                      # same random_state as the split and the labs

sys.path.insert(0, str(RACINE / "src/features"))
from pipeline import CIBLE, separer_xy  # noqa: E402


def charger(nom: str):
    """nom = 'train' or 'validation'. test.csv is refused: it is opened once, in Step 05."""
    if nom not in ("train", "validation"):
        raise ValueError("Step 04 only uses train and validation; the test set stays closed until Step 05.")
    return separer_xy(pd.read_csv(SPLIT / f"{nom}.csv"))


def evaluer(y_vrai, y_pred) -> dict:
    """P of the (T, P, E) triplet. All in TND except R² (no unit) and MAPE (%)."""
    y_vrai, y_pred = np.asarray(y_vrai, float), np.asarray(y_pred, float)
    return {
        "MAE": mean_absolute_error(y_vrai, y_pred),          # main metric: mean |R_i|
        "MedAE": median_absolute_error(y_vrai, y_pred),      # median |R_i|, robust to a few huge errors
        "RMSE": root_mean_squared_error(y_vrai, y_pred),     # sqrt(mean R_i^2), punishes big errors
        "R2": r2_score(y_vrai, y_pred),                      # 1 - S_model / S_constant-mean
        "MAPE": 100 * mean_absolute_percentage_error(y_vrai, y_pred),   # mean |R_i| / y_i, in %
    }


def ligne(nom: str, m: dict, largeur: int = 42) -> str:
    return (f"  {nom:{largeur}} MAE {m['MAE']:8,.0f}  MedAE {m['MedAE']:8,.0f}  RMSE {m['RMSE']:8,.0f}"
            f"  R² {m['R2']:6.3f}  MAPE {m['MAPE']:5.1f}%")


class Rapport:
    """Prints and collects lines, then writes them to a results file."""

    def __init__(self):
        self.lignes = []

    def __call__(self, *a):
        s = " ".join(str(x) for x in a)
        print(s)
        self.lignes.append(s)

    def section(self, titre):
        self("")
        self("=" * 100)
        self(titre)
        self("=" * 100)

    def ecrire(self, fichier: Path):
        fichier.parent.mkdir(parents=True, exist_ok=True)
        fichier.write_text("\n".join(self.lignes) + "\n", encoding="utf-8")
        print(f"\nwritten: {fichier.relative_to(RACINE)}")


TABLEAU = RES_04 / "scores_validation.csv"


def enregistrer_score(modele: str, etape: str, m_val: dict, m_train: dict | None = None, secondes: float | None = None):
    """Upsert one row of the running validation table (one row per model, latest run wins)."""
    ligne_ = {"modele": modele, "etape": etape, **{f"val_{k}": v for k, v in m_val.items()}}
    if m_train is not None:
        ligne_.update({"train_MAE": m_train["MAE"], "train_R2": m_train["R2"]})
    if secondes is not None:
        ligne_["secondes_fit"] = secondes
    t = pd.read_csv(TABLEAU, dtype={"etape": str}) if TABLEAU.exists() else pd.DataFrame()
    if len(t):
        t = t[t["modele"] != modele]
    t = pd.concat([t, pd.DataFrame([ligne_])], ignore_index=True)
    TABLEAU.parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(TABLEAU, index=False, float_format="%.4f")
