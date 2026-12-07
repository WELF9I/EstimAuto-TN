"""Baselines B0 and B1 [Ch01]: the trivial references every model must beat.

B0 = the median price of the training set, predicted for every car (no feature used).
B1 = the median price of the car's (brand, age band) group in the training set: the
     "rule of thumb" of a Tunisian buyer, written as a model. A group with fewer than
     `min_groupe` training listings falls back to the brand median, then to B0.

Both are sklearn estimators, so they go through the same evaluation code as the real models.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin

TRANCHES_AGE = [-1, 2, 5, 10, 15, 100]          # 0-2, 3-5, 6-10, 11-15, 16+ years (Step 02 plan)
NOMS_TRANCHES = ["0-2", "3-5", "6-10", "11-15", "16+"]


def tranche_age(age) -> pd.Series:
    return pd.cut(pd.Series(age).reset_index(drop=True), TRANCHES_AGE, labels=NOMS_TRANCHES).astype(str)


class B0MedianeGlobale(BaseEstimator, RegressorMixin):
    def fit(self, X, y):
        self.mediane_ = float(np.median(y))
        return self

    def predict(self, X):
        return np.full(len(X), self.mediane_)


class B1MedianeMarqueAge(BaseEstimator, RegressorMixin):
    def __init__(self, min_groupe: int = 5):
        self.min_groupe = min_groupe

    def fit(self, X, y):
        d = pd.DataFrame({"marque": X["marque"].to_numpy(), "tranche": tranche_age(X["age_annees"]),
                          "y": np.asarray(y)})
        self.mediane_ = float(d["y"].median())
        par_marque = d.groupby("marque")["y"].agg(["median", "size"])
        self.par_marque_ = par_marque.loc[par_marque["size"] >= self.min_groupe, "median"].to_dict()
        par_groupe = d.groupby(["marque", "tranche"])["y"].agg(["median", "size"])
        self.par_groupe_ = par_groupe.loc[par_groupe["size"] >= self.min_groupe, "median"].to_dict()
        return self

    def predict(self, X):
        marques = X["marque"].to_numpy()
        tranches = tranche_age(X["age_annees"]).to_numpy()
        self.niveau_ = np.array([0 if (m, t) in self.par_groupe_ else 1 if m in self.par_marque_ else 2
                                 for m, t in zip(marques, tranches)])
        return np.array([self.par_groupe_.get((m, t), self.par_marque_.get(m, self.mediane_))
                         for m, t in zip(marques, tranches)])
