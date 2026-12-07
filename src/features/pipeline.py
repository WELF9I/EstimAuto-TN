"""Step 03.5: the leak-free preprocessing Pipeline [Ch02][Ch02.1][L01].

Every model of Steps 04-05 is built as

    Pipeline([("prep", construire_preprocesseur()), ("modele", <estimator>)])

so that imputation, rare-category grouping, One-Hot encoding and scaling are learned
(`fit`) on the training part only, and simply applied (`transform`) to validation,
test, Zayani 2024 and, in the app, to one new listing. Inside cross-validation the
same object is re-fitted on each training fold, so no fold ever sees its own
validation data.

This module only defines the objects; `verifier_pipeline.py` runs the checks.
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

CIBLE = "prix_tnd"

NUMERIQUES = ["age_annees", "kilometrage_km", "km_par_an", "cylindree_l", "puissance_fiscale_cv"]

# Low-cardinality categories: every value keeps its own column.
CATEGORIELLES = ["carburant", "boite_vitesses", "carrosserie", "etat", "couleur"]

# High-cardinality categories: values seen fewer than `seuil` times IN THE TRAINING DATA
# are grouped into one "infrequent" column (OneHotEncoder min_frequency, learned at fit).
# - marque_modele = brand + model (the model name alone is ambiguous: "Autre", "inconnu").
#   A rare model still keeps its brand through the `marque` column.
SEUILS_RARES = {"marque": 5, "marque_modele": 20, "gouvernorat": 20}

OPTIONS = ["opt_toutes_options", "opt_jantes_alu", "opt_camera", "opt_gps", "opt_cuir",
           "opt_toit_ouvrant", "opt_premiere_main", "opt_importe_fcr", "opt_carnet_entretien"]

INCONNU = "inconnu"


def ajouter_marque_modele(X: pd.DataFrame) -> pd.DataFrame:
    """Row-wise, no statistic: 'Peugeot' + '208' -> 'Peugeot 208'. A missing model gives 'Peugeot inconnu'.
    Categorical columns are turned into plain object dtype so SimpleImputer handles pandas' str dtype."""
    X = X.copy()
    X["marque_modele"] = X["marque"].astype(str) + " " + X["modele"].astype(object).fillna(INCONNU).astype(str)
    for c in CATEGORIELLES + list(SEUILS_RARES):
        if c in X:
            X[c] = X[c].astype(object).where(X[c].notna(), np.nan)
    return X


def _noms_marque_modele(transformer, noms_entree):
    return np.append(np.asarray(noms_entree, dtype=object), "marque_modele")


def construire_preprocesseur(avec_options: bool = True, avec_couleur: bool = True) -> Pipeline:
    """The ColumnTransformer of lab L01, plus rare-category grouping.

    avec_options=False / avec_couleur=False are the ablation variants (H3, colour),
    and avec_options=False is also the variant usable on Zayani 2024 (no text, no options).
    """
    numerique = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),          # median of train
        ("scaler", StandardScaler()),                           # x~ = (x - x̄) / σ, x̄ and σ of train
    ])
    categ = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value=INCONNU)),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    transformateurs = [
        ("num", numerique, NUMERIQUES),
        ("cat", categ, [c for c in CATEGORIELLES if avec_couleur or c != "couleur"]),
    ]
    for col, seuil in SEUILS_RARES.items():
        transformateurs.append((f"rare_{col}", Pipeline([
            ("imputer", SimpleImputer(strategy="constant", fill_value=INCONNU)),
            # unseen values at transform time fall into the same "infrequent" column
            ("onehot", OneHotEncoder(min_frequency=seuil, handle_unknown="infrequent_if_exist",
                                     sparse_output=False)),
        ]), [col]))
    if avec_options:
        transformateurs.append(("opt", "passthrough", OPTIONS))     # already 0/1

    return Pipeline([
        ("marque_modele", FunctionTransformer(ajouter_marque_modele, feature_names_out=_noms_marque_modele)),
        ("colonnes", ColumnTransformer(transformateurs, remainder="drop", verbose_feature_names_out=True)),
    ])


def avec_cible_log(modele) -> TransformedTargetRegressor:
    """The model learns log(price); predictions come back in TND (exp), so MAE/RMSE are in TND."""
    return TransformedTargetRegressor(regressor=modele, func=np.log, inverse_func=np.exp)


def separer_xy(df: pd.DataFrame):
    """X = every column except the target; the Pipeline itself keeps only the useful ones."""
    return df.drop(columns=[CIBLE]), df[CIBLE]


TRANCHES_AGE = [-1, 2, 5, 10, 15, 100]


def masque_prix_plausibles(train: pd.DataFrame, facteur: float = 4.0) -> pd.Series:
    """Plausibility rule found in the EDA (03.4), to apply to the TRAINING data only.

    A price is implausible if it is more than `facteur` x, or less than 1/`facteur` x,
    the median price of its brand x age band, medians computed on `train` itself.
    Returns True for the rows to KEEP. Validation, test and Zayani are never filtered:
    the evaluation always uses all their listings. In 5-fold CV, call it on each
    training fold only.
    """
    ratio = ratio_prix_mediane(train)
    return (ratio <= facteur) & (ratio >= 1 / facteur)


def ratio_prix_mediane(train: pd.DataFrame) -> pd.Series:
    """Price / median price of the same brand x age band, medians of `train` itself."""
    tranche = pd.cut(train["age_annees"], TRANCHES_AGE)
    mediane = train.groupby(["marque", tranche], observed=True)[CIBLE].transform("median")
    return train[CIBLE] / mediane
