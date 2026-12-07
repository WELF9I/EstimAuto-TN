"""Step 03.5: fit the preprocessing Pipeline on train.csv ONLY and check it [Ch02][Ch02.1][L01].

Reads : data/clean/split/train.csv, validation.csv, data/clean/zayani_2024_final.csv
        (test.csv is NOT read: it stays closed until Step 05)
Writes: reports/resultats/resultats_pipeline.txt   (every number quoted in the doc)
        data/clean/split/train_prix_implausibles.csv           (ids flagged by the plausibility rule)

No model is trained here: this step only prepares and verifies X.
Run from the repo root:  python src/features/verifier_pipeline.py
"""
import sys
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline import (CIBLE, NUMERIQUES, OPTIONS, SEUILS_RARES, construire_preprocesseur,  # noqa: E402
                      masque_prix_plausibles, ratio_prix_mediane, separer_xy)

SPLIT = Path("data/clean/split")
OUT = Path("reports/resultats")
OUT.mkdir(parents=True, exist_ok=True)
lignes = []


def out(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    lignes.append(s)


def section(t):
    out("")
    out("=" * 78)
    out(t)
    out("=" * 78)


train = pd.read_csv(SPLIT / "train.csv")
val = pd.read_csv(SPLIT / "validation.csv")
zay = pd.read_csv("data/clean/zayani_2024_final.csv")
X_tr, y_tr = separer_xy(train)
X_va, y_va = separer_xy(val)

# ------------------------------------------------------------------ 1. fit on train only
section("1. Fit on train only, transform train and validation")
prep = construire_preprocesseur()
Z_tr = prep.fit_transform(X_tr)          # fit = learn medians, x̄, σ, categories on TRAIN
Z_va = prep.transform(X_va)              # transform only: nothing learned from validation
noms = prep.get_feature_names_out()
out(f"  X train   : {X_tr.shape} -> {Z_tr.shape}")
out(f"  X valid.  : {X_va.shape} -> {Z_va.shape}")
blocs = pd.Series([n.split("__")[0] for n in noms]).value_counts().reindex(
    ["num", "cat"] + [f"rare_{c}" for c in SEUILS_RARES] + ["opt"])
for b, k in blocs.items():
    out(f"    {b:20} {k:4} columns")
out(f"  missing values left: train {np.isnan(Z_tr).sum()}, validation {np.isnan(Z_va).sum()}")
assert not np.isnan(Z_tr).any() and not np.isnan(Z_va).any()
assert Z_tr.shape[1] == Z_va.shape[1]

# ------------------------------------------------------------------ 2. what was learned = train statistics exactly
section("2. Proof that the parameters come from train only")
ct = prep.named_steps["colonnes"]
imp = ct.named_transformers_["num"].named_steps["imputer"]
sc = ct.named_transformers_["num"].named_steps["scaler"]
med_tr = X_tr[NUMERIQUES].median()
med_va = X_va[NUMERIQUES].median()
out(f"  {'variable':22} {'median learned':>15} {'train median':>13} {'valid. median':>14}")
for c, m in zip(NUMERIQUES, imp.statistics_):
    out(f"  {c:22} {m:15,.2f} {med_tr[c]:13,.2f} {med_va[c]:14,.2f}")
assert np.allclose(imp.statistics_, med_tr.values)
imputed_tr = X_tr[NUMERIQUES].fillna(med_tr)
assert np.allclose(sc.mean_, imputed_tr.mean().values)
assert np.allclose(sc.scale_, imputed_tr.std(ddof=0).values)     # StandardScaler: σ with ÷n, as in the course
out("  -> imputer medians == train medians, scaler x̄ and σ (÷n) == train mean and std  ✓")

section("3. Centring check [Ch02.1]: train exactly centred, validation not")
k = len(NUMERIQUES)
out(f"  {'variable':22} {'train mean':>11} {'train std':>10} {'valid. mean':>12} {'valid. std':>11}")
for j, c in enumerate(NUMERIQUES):
    out(f"  {c:22} {Z_tr[:, j].mean():11.4f} {Z_tr[:, j].std():10.4f} {Z_va[:, j].mean():12.4f} {Z_va[:, j].std():11.4f}")
assert np.allclose(Z_tr[:, :k].mean(axis=0), 0) and np.allclose(Z_tr[:, :k].std(axis=0), 1)
assert not np.allclose(Z_va[:, :k].mean(axis=0), 0, atol=1e-3)
out("  -> train mean 0 / std 1 exactly; validation close but not exactly 0 / 1: no leakage  ✓")

# ------------------------------------------------------------------ 4. categories
section("4. Categories and rare-value grouping (learned on train)")
for col, seuil in SEUILS_RARES.items():
    enc = ct.named_transformers_[f"rare_{col}"].named_steps["onehot"]
    gardees = len(enc.categories_[0]) - len(enc.infrequent_categories_[0] if enc.infrequent_categories_[0] is not None else [])
    rares = enc.infrequent_categories_[0]
    n_rares = 0 if rares is None else len(rares)
    vals_tr = ct.named_transformers_[f"rare_{col}"].named_steps["imputer"].transform(
        prep.named_steps["marque_modele"].transform(X_tr)[[col]]).ravel()
    vals_va = ct.named_transformers_[f"rare_{col}"].named_steps["imputer"].transform(
        prep.named_steps["marque_modele"].transform(X_va)[[col]]).ravel()
    connus = set(enc.categories_[0]) - set([] if rares is None else rares)
    out(f"  {col:15} threshold {seuil:>2}: {gardees:3} values keep their column, {n_rares:3} grouped as 'infrequent'"
        f" -> train rows in a kept value {np.isin(vals_tr, list(connus)).mean():.0%}, validation {np.isin(vals_va, list(connus)).mean():.0%}")
    if col == "marque_modele":
        jamais = ~np.isin(vals_va, enc.categories_[0])
        out(f"  {'':15} validation listings whose brand+model never appears in train: {jamais.sum()} ({jamais.mean():.1%})"
            " -> encoded as 'infrequent', their brand column still says which brand it is")
    if col == "marque" and rares is not None:
        out(f"  {'':15} grouped brands: {', '.join(sorted(rares))}")
    if col == "gouvernorat" and rares is not None:
        out(f"  {'':15} grouped governorates: {', '.join(sorted(rares))}")
enc_cat = ct.named_transformers_["cat"].named_steps["onehot"]
for c, cats in zip(dict((n, cols) for n, _, cols in ct.transformers_)["cat"], enc_cat.categories_):
    out(f"  {c:15} {len(cats)} columns: {', '.join(map(str, cats))}")

# ------------------------------------------------------------------ 5. a brand-new listing (the app case)
section("5. Robustness: a new listing with unseen values and missing fields (the app case)")
nouvelle = X_tr.iloc[[0]].copy()
nouvelle[["marque", "modele"]] = ["MarqueInconnue", "ModeleX"]
nouvelle[["kilometrage_km", "km_par_an", "cylindree_l", "puissance_fiscale_cv", "carrosserie", "couleur", "gouvernorat"]] = np.nan
z = prep.transform(nouvelle)
out(f"  unseen brand + model, 7 missing fields -> {z.shape[1]} columns, NaN: {np.isnan(z).sum()}  ✓")
assert not np.isnan(z).any()

# ------------------------------------------------------------------ 6. variants and Zayani
section("6. Ablation variants and Zayani 2024")
for nom, kw in [("full", {}), ("without options (H3)", {"avec_options": False}),
                ("without colour", {"avec_couleur": False})]:
    p = construire_preprocesseur(**kw).fit(X_tr)
    out(f"  {nom:22} {len(p.get_feature_names_out()):4} columns")
p_zay = construire_preprocesseur(avec_options=False).fit(X_tr.drop(columns=OPTIONS))
Zz = p_zay.transform(separer_xy(zay)[0])
out(f"  Zayani 2024 ({len(zay)} rows, no option flags): transformed by the 'without options' variant fitted on"
    f" train -> {Zz.shape}, NaN: {np.isnan(Zz).sum()}  ✓")

# ------------------------------------------------------------------ 7. saved and reloaded (joblib, for the app)
section("7. Save / reload with joblib (what the app will do)")
with tempfile.TemporaryDirectory() as d:
    f = Path(d) / "prep.joblib"
    joblib.dump(prep, f)
    p2 = joblib.load(f)
    same = np.array_equal(p2.transform(X_va), Z_va)
out(f"  reloaded pipeline gives the identical validation matrix: {same}  ✓")
assert same

# ------------------------------------------------------------------ 8. plausibility rule (train only)
section("8. Plausibility rule from the EDA: flagged on train only")
garder = masque_prix_plausibles(train)
flag = train.loc[~garder, ["id", "marque", "modele", "annee", "kilometrage_km", "prix_tnd"]]
out(f"  train listings flagged (price > 4x or < 1/4 of its brand x age-band median): {len(flag)} of {len(train)}"
    f"  ({(ratio_prix_mediane(train) > 4).sum()} too high, {(ratio_prix_mediane(train) < 0.25).sum()} too low)")
out(f"  train without them: {garder.sum()} listings. Validation ({len(val)}) and test are NOT filtered.")
flag.to_csv(SPLIT / "train_prix_implausibles.csv", index=False, encoding="utf-8-sig")
out(f"  ids written to {SPLIT / 'train_prix_implausibles.csv'}; whether to drop them is decided on the validation MAE (Step 05)")

(OUT / "resultats_pipeline.txt").write_text("\n".join(lignes) + "\n", encoding="utf-8")
print(f"\nwritten: {OUT / 'resultats_pipeline.txt'}")
