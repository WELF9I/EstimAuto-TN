"""Step 03.2.3: derived variables, then drop the free text.

Input : data/clean/voitures_2026_nettoye.csv, data/clean/zayani_2024_nettoye.csv (from 03.2.2)
Output: data/clean/voitures_2026_final.csv   dataset ready for the 60/20/20 split (03.3)
        data/clean/zayani_2024_final.csv     same columns, without the option flags (no text)

Derived columns (each computed from ONE row only, no statistic of the data, so no leakage):
    age_annees   = annee_publication - annee   (age at the time of the ad, never today's date)
    km_par_an    = kilometrage_km / max(age_annees, 1)
    opt_*        = 9 option flags (0/1) found by keyword rules in titre + description
                   (no NLP model, adapted from Bergmann & Feuerriegel 2025)

Run from the repo root:  python src/data/variables_derivees.py
"""
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

CLEAN = Path("data/clean")

# Keyword rules on the normalized text (lower case, no accents).
OPTIONS = {
    "opt_toutes_options": r"\b(?:toutes?|tous|tout|full)[ \-]*(?:les )?options?\b|\bfull[ \-]?option",
    "opt_jantes_alu": r"\bjantes?\b|\bjente?s?\b|\balu\b|\baluminium\b|\balliage\b",
    "opt_camera": r"\bcam[eé]ra",
    "opt_gps": r"\bgps\b|\bnavigation\b|\bcarplay\b|\bandroid ?auto\b",
    "opt_cuir": r"\bcuir\b|\bleather\b",
    "opt_toit_ouvrant": r"\btoit[ \-]*(?:ouvrant|panoramique|pano\b|vitre)|\bsunroof\b",
    "opt_premiere_main": r"\b(?:1|1ere|1er|1 ere|premi?ere?)[ \-]*main\b",
    "opt_importe_fcr": r"\bfcr\b|\bimport(?:e|ee|es|ees)?\b(?! ?export)",
    "opt_carnet_entretien": r"\bcarnet\b|\bhistorique (?:d'|de )?entretien",
}
NEGATIONS = ("sans ", "pas de ", "pas d'", "non ", "aucun ")


def normaliser(s):
    s = unicodedata.normalize("NFD", str(s).lower())
    return "".join(c for c in s if unicodedata.category(c) != "Mn")


def drapeau(texte, motif):
    """1 if the keyword appears without a negation just before it ('sans toit ouvrant')."""
    for m in re.finditer(motif, texte):
        avant = texte[max(0, m.start() - 8):m.start()]
        if not any(avant.endswith(n) for n in NEGATIONS):
            return 1
    return 0


def deriver(df, avec_texte):
    df = df.copy()
    df["age_annees"] = (df["annee_publication"] - df["annee"]).clip(lower=0)
    df["km_par_an"] = (df["kilometrage_km"] / df["age_annees"].clip(lower=1)).round()
    if avec_texte:
        texte = (df["titre"].fillna("") + " \n " + df["description"].fillna("")).map(normaliser)
        for col, motif in OPTIONS.items():
            df[col] = texte.map(lambda t: drapeau(t, re.compile(motif) if isinstance(motif, str) else motif))
    return df


COLONNES = ["id", "source", "id_origine", "date_publication", "annee_publication", "prix_tnd",
            "marque", "modele", "annee", "kilometrage_km", "carburant", "boite_vitesses",
            "cylindree_l", "puissance_fiscale_cv", "carrosserie", "etat", "gouvernorat", "couleur",
            "age_annees", "km_par_an"] + list(OPTIONS)


def main():
    lire = lambda f: pd.read_csv(CLEAN / f, encoding="utf-8-sig")
    V = deriver(lire("voitures_2026_nettoye.csv"), avec_texte=True)
    Z = deriver(lire("zayani_2024_nettoye.csv"), avec_texte=False)

    V[COLONNES].to_csv(CLEAN / "voitures_2026_final.csv", index=False, encoding="utf-8-sig")
    Z[[c for c in COLONNES if c in Z]].to_csv(CLEAN / "zayani_2024_final.csv", index=False, encoding="utf-8-sig")

    print(f"voitures_2026_final.csv: {len(V)} rows x {len(COLONNES)} columns (titre and description dropped)")
    print(f"zayani_2024_final.csv:   {len(Z)} rows x {len([c for c in COLONNES if c in Z])} columns")
    print("\nage_annees:", V["age_annees"].describe().round(1).to_dict())
    print("km_par_an:", V["km_par_an"].describe(percentiles=[.5, .95, .99]).round(0).to_dict())
    print("\nOption flags (ads with the option):")
    for col in OPTIONS:
        n = int(V[col].sum())
        print(f"  {col:22} {n:5}  ({n / len(V):.1%})")


if __name__ == "__main__":
    main()
