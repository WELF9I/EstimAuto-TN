"""Step 03.2.2: clean the unified datasets (rows and values), with a cleaning log.

Inputs  (from 03.2.1, same French column names):
    data/raw/unifie/scraping_tayara_2026.csv
    data/raw/unifie/kaggle_khlifi_2026.csv
    data/raw/unifie/kaggle_zayani_2024.csv
Outputs:
    data/clean/voitures_2026_nettoye.csv   our scrape + Khlifi, merged (training data)
    data/clean/zayani_2024_nettoye.csv     Zayani, same rules, kept apart (drift check H6)
    data/clean/journal_nettoyage.csv       every rule with row / value counts before and after

No leakage: every rule is a fixed, hand-written rule (thresholds chosen from domain
knowledge, never computed from the data: no mean, median, quantile or model). Rules
apply to each row on its own, so running them before the 60/20/20 split leaks nothing.
Remaining missing values in the features are NOT imputed here: imputation is learned
on the training set only, inside the Pipeline (03.5).

Run from the repo root:  python src/data/nettoyer.py
"""
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

IN = Path("data/raw/unifie")
OUT = Path("data/clean")

# ---------------------------------------------------------------- fixed rules
PRIX_MIN, PRIX_MAX = 3_000, 1_000_000        # TND, plausible asking price of a car
PRIX_SEUIL_LUXE = 300_000                    # above this, only premium brands are plausible
MARQUES_PREMIUM = {"Mercedes-Benz", "BMW", "Audi", "Porsche", "Land Rover", "Jaguar",
                   "Lexus", "Bentley", "Ferrari", "Maserati", "Cadillac", "Hummer", "Volvo"}
ANNEE_MIN = 1980
KM_MAX = 1_000_000
CV_MIN, CV_MAX = 2, 60                       # fiscal power of a passenger car, in CV

# Scope: passenger cars only (Step 01 decision)
ETATS_HORS_PERIMETRE = {"RS", "Non dédouanné", "Pièces manquantes"}
CARROSSERIES_HORS_PERIMETRE = {"Utilitaire", "Pick up"}
MARQUES_HORS_PERIMETRE = {"Iveco", "Foton"}  # trucks only
MODELES_UTILITAIRES = re.compile(
    r"\b(?:canter|ducato|hi ?ace|sprinter|crafter|master|boxer|jumper|transit|daily|"
    r"nkr|npr|king ?long)\b")
TITRE_TAXI_LOUAGE = re.compile(r"\b(?:taxi|louage)\b")

ALIAS_MARQUES = {"mercedes": "Mercedes-Benz", "vw": "Volkswagen", "range rover": "Land Rover",
                 "citroën": "Citroen", "hyundai": "Hyundai"}

CATEGORIELLES = ["carburant", "boite_vitesses", "carrosserie", "couleur", "etat", "gouvernorat"]
SORTIE = ["id", "source", "id_origine", "marque", "modele", "annee", "kilometrage_km",
          "carburant", "boite_vitesses", "cylindree_l", "puissance_fiscale_cv", "carrosserie",
          "couleur", "etat", "gouvernorat", "prix_tnd", "date_publication",
          "annee_publication", "titre", "description"]


class Journal:
    """Cleaning log: one line per rule, with counts before and after."""

    def __init__(self):
        self.lignes = []

    def lignes_(self, jeu, regle, avant, apres, detail=""):
        self.lignes.append({"jeu": jeu, "regle": regle, "lignes_avant": avant,
                            "lignes_apres": apres, "lignes_supprimees": avant - apres,
                            "valeurs_modifiees": "", "detail": detail})

    def valeurs(self, jeu, regle, n, total, detail=""):
        self.lignes.append({"jeu": jeu, "regle": regle, "lignes_avant": total,
                            "lignes_apres": total, "lignes_supprimees": 0,
                            "valeurs_modifiees": int(n), "detail": detail})


def sans_accents(s):
    return "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")


def nombre(s):
    """Parse a raw number: '68000.0', '153.000' (dot = thousands), '1 200' -> float or NaN."""
    if not isinstance(s, str) or not s.strip():
        return np.nan
    s = s.strip().replace(" ", "").replace(" ", "")
    if re.fullmatch(r"\d{1,3}(\.\d{3})+", s):        # 153.000 / 1.200.000
        s = s.replace(".", "")
    s = s.replace(",", ".")
    try:
        return float(s)
    except ValueError:
        return np.nan


def est_bidon(v):
    """Placeholder numbers typed by sellers: 1111, 999999, 55111111, 12345..."""
    if pd.isna(v):
        return False
    s = str(int(v)) if v == int(v) else str(v)
    # 4+ identical digits 1-8 (1111, 55111111) or only 9s (9999, 999999) or 1234...;
    # 49999 / 119999 are real "psychological" prices and are kept
    return bool(re.search(r"([1-8])\1{3,}", s) or re.fullmatch(r"9{4,}", s)) or "1234" in s


def annee_brute(s, annee_pub):
    """Read the year field. Returns a year or NaN."""
    if not isinstance(s, str) or not s.strip():
        return np.nan
    s = s.strip()
    if re.fullmatch(r"\d{4}(\.0+)?", s):
        a = int(s[:4])
    elif re.search(r"[./\-]", s):                          # dates typed in: 12.2017, 23.11.2016
        m = re.findall(r"(?<!\d)(19[89]\d|20[0-3]\d)(?!\d)", s.replace("..", "."))
        a = int(m[-1]) if m else np.nan
    elif re.fullmatch(r"(8\d|9\d)", s):                    # 98 -> 1998
        a = 1900 + int(s)
    else:
        return np.nan
    return a if ANNEE_MIN <= a <= annee_pub + 1 else np.nan


ANNEE_TEXTE = re.compile(r"(?:annee|modele|model|mod)\s*:?\s*((?:19[89]|20[0-3])\d)\b")


def annee_du_texte(titre, description, annee_pub):
    """Recover a missing year only when the text says 'année 2019' / 'modèle 2019'."""
    t = sans_accents(f"{titre} {description}".lower())
    for m in ANNEE_TEXTE.finditer(t):
        a = int(m.group(1))
        if ANNEE_MIN <= a <= annee_pub + 1:
            return a
    return np.nan


def nettoyer(df, jeu, journal, annee_pub_fixe=None, vocab_marques=None):
    df = df.copy()
    n0 = len(df)
    journal.lignes_(jeu, "Chargement", n0, n0)
    df["id_origine"] = df["id"] if "id" in df else np.arange(1, n0 + 1)
    for col in ["titre", "description"]:
        if col not in df:
            df[col] = ""

    # ---- text cleanup: strip spaces, empty string -> missing
    for col in ["marque", "modele"] + CATEGORIELLES:
        df[col] = df[col].fillna("").str.strip().str.replace(r"\s+", " ", regex=True)
        df.loc[df[col] == "", col] = np.nan

    # ---- publication year
    if annee_pub_fixe is None:
        dates = pd.to_datetime(df["date_publication"], errors="coerce", utc=True)
        df["date_publication"] = dates.dt.strftime("%Y-%m-%d")
        df["annee_publication"] = dates.dt.year
    else:
        df["date_publication"] = np.nan
        df["annee_publication"] = annee_pub_fixe

    # ---- brand: one spelling per brand, then recover missing brands from the title
    avant = df["marque"].copy()
    df["marque"] = df["marque"].map(lambda m: vocab_marques.get(m.lower(), m) if isinstance(m, str) else m)
    journal.valeurs(jeu, "Marque : une seule orthographe par marque (mini -> Mini)",
                    ((avant != df["marque"]) & avant.notna()).sum(), len(df))
    manquantes = df["marque"].isna()
    noms = sorted(set(vocab_marques.values()) - {"Autres"}, key=len, reverse=True)
    motifs = [(re.compile(r"\b" + re.escape(sans_accents(k.lower())) + r"\b"), v)
              for k, v in list(ALIAS_MARQUES.items()) + [(n, n) for n in noms]]

    def marque_du_titre(t):
        t = sans_accents(str(t).lower())
        for motif, marque in motifs:
            if motif.search(t):
                return marque
        return np.nan

    trouvees = df.loc[manquantes, "titre"].map(marque_du_titre).dropna()
    df.loc[trouvees.index, "marque"] = trouvees.astype(str)
    journal.valeurs(jeu, "Marque manquante retrouvée dans le titre",
                    (manquantes & df["marque"].notna()).sum(), len(df),
                    f"{manquantes.sum()} marques manquantes au départ")

    # ---- year
    brut = df["annee"]
    df["annee"] = [annee_brute(s, ap) for s, ap in zip(brut, df["annee_publication"])]
    rempli = brut.fillna("").str.strip() != ""
    journal.valeurs(jeu, "Année invalide -> manquante (-2, 0, 20211, 888888...)",
                    (rempli & df["annee"].isna()).sum(), len(df),
                    f"plage valide [{ANNEE_MIN} ; année de publication + 1]; "
                    "dates saisies (12.2017) et 2 chiffres (98 -> 1998) corrigées")
    corrigees = rempli & df["annee"].notna() & ~brut.str.fullmatch(r"\d{4}(\.0+)?").fillna(False)
    journal.valeurs(jeu, "Année saisie comme une date ou sur 2 chiffres -> corrigée", corrigees.sum(), len(df))
    manq = df["annee"].isna()
    df.loc[manq, "annee"] = [annee_du_texte(t, d, ap) for t, d, ap in
                             zip(df.loc[manq, "titre"], df.loc[manq, "description"],
                                 df.loc[manq, "annee_publication"])]
    journal.valeurs(jeu, "Année manquante retrouvée dans le texte ('année 2019', 'modèle 2019')",
                    (manq & df["annee"].notna()).sum(), len(df))
    age = df["annee_publication"] - df["annee"]

    # ---- mileage
    km = df["kilometrage_km"].map(nombre)
    regles_km = [
        ("Kilométrage bidon (999999, 111111...) -> manquant", km.map(est_bidon)),
        (f"Kilométrage > {KM_MAX:,} km -> manquant".replace(",", " "), km > KM_MAX),
        ("Kilométrage = 0 sur une voiture de 2 ans ou plus -> manquant", (km == 0) & (age >= 2)),
        ("Kilométrage négatif -> manquant", km < 0),
        ("Kilométrage de 1 à 9 sur une voiture de 2 ans ou plus (illisible) -> manquant",
         (km >= 1) & (km < 10) & (age >= 2)),
    ]
    for regle, masque in regles_km:
        masque = masque.fillna(False)
        journal.valeurs(jeu, regle, masque.sum(), len(df))
        km[masque] = np.nan
    milliers = (km >= 10) & (km < 1000) & (age >= 2)
    journal.valeurs(jeu, "Kilométrage de 10 à 999 écrit en milliers (158 -> 158 000) sur une voiture de 2 ans ou plus",
                    milliers.sum(), len(df))
    km[milliers] = km[milliers] * 1000
    df["kilometrage_km"] = km

    # ---- price (the target); each rule is logged in the order it is applied
    p = df["prix_tnd"].map(nombre)
    total = len(df)

    def regle_prix(regle, masque, detail=""):
        masque = masque.fillna(False)
        journal.valeurs(jeu, regle, masque.sum(), total, detail)
        return masque

    m = regle_prix("Prix bidon (1111, 999999, 55111111, 1234) -> manquant", p.map(est_bidon)); p[m] = np.nan
    m = regle_prix("Prix = 0, 1 ou 2 (prix non indiqué) -> manquant", p <= 2); p[m] = np.nan
    m = regle_prix("Prix écrit en milliers (35 -> 35 000 TND)", (p > 2) & (p < 1000),
                   "vérifié : le prix corrigé est proche de la médiane marque × année dans ~70 % des cas")
    p[m] = p[m] * 1000
    m = regle_prix("Prix écrit en millimes (45 000 000 -> 45 000 TND)", p >= 10_000_000); p[m] = p[m] / 1000
    m = regle_prix(f"Prix hors de [{PRIX_MIN:,} ; {PRIX_MAX:,}] TND -> manquant".replace(",", " "),
                   (p < PRIX_MIN) | (p > PRIX_MAX)); p[m] = np.nan
    m = regle_prix(f"Prix > {PRIX_SEUIL_LUXE:,} TND pour une marque non premium -> manquant".replace(",", " "),
                   (p > PRIX_SEUIL_LUXE) & ~df["marque"].isin(MARQUES_PREMIUM)); p[m] = np.nan
    df["prix_tnd"] = p

    # ---- fiscal power and engine size
    cv = df["puissance_fiscale_cv"].map(nombre)
    m = ((cv < CV_MIN) | (cv > CV_MAX)).fillna(False)
    journal.valeurs(jeu, f"Puissance fiscale hors de [{CV_MIN} ; {CV_MAX}] CV -> manquante "
                         "(0, 110 = chevaux réels, 1.6 = cylindrée)", m.sum(), len(df))
    cv[m] = np.nan
    df["puissance_fiscale_cv"] = cv
    cyl = df["cylindree"].fillna("").str.replace("<1.0L", "1.0", regex=False) \
        .str.replace(">4.0L", "4.0", regex=False).str.replace("L", "", regex=False)
    df["cylindree_l"] = pd.to_numeric(cyl, errors="coerce")

    # ---- row filters
    def filtre(regle, masque, detail=""):
        nonlocal df
        avant = len(df)
        df = df[~masque.fillna(False)]
        journal.lignes_(jeu, regle, avant, len(df), detail)

    filtre("Hors périmètre : état RS, non dédouané ou pièces manquantes",
           df["etat"].isin(ETATS_HORS_PERIMETRE))
    filtre("Hors périmètre : carrosserie Utilitaire ou Pick up",
           df["carrosserie"].isin(CARROSSERIES_HORS_PERIMETRE))
    filtre("Hors périmètre : marque de camions (Iveco, Foton)", df["marque"].isin(MARQUES_HORS_PERIMETRE))
    filtre("Hors périmètre : modèle utilitaire (Ducato, Hiace, Canter, Master...)",
           df["modele"].fillna("").str.lower().str.contains(MODELES_UTILITAIRES)
           | df["titre"].fillna("").str.lower().str.contains(MODELES_UTILITAIRES))
    filtre("Hors périmètre : taxi ou louage dans le titre (la licence est dans le prix)",
           df["titre"].fillna("").str.lower().map(sans_accents).str.contains(TITRE_TAXI_LOUAGE))
    filtre("Prix (cible) manquant ou invalide : supprimé (on n'impute jamais la cible)",
           df["prix_tnd"].isna())
    filtre("Année manquante : supprimée (variable la plus importante, pas d'imputation)",
           df["annee"].isna())
    filtre("Marque manquante : supprimée (champ obligatoire)", df["marque"].isna())
    return df


def dedoublonner(df, jeu, journal):
    """Same ad posted several times (or in both sources): keep the most recent copy."""
    cles = ["marque", "modele", "annee", "kilometrage_km", "carburant", "boite_vitesses",
            "cylindree_l", "puissance_fiscale_cv", "carrosserie", "couleur", "etat",
            "gouvernorat", "prix_tnd", "titre", "description"]
    norm = df[cles].astype(str).apply(lambda c: c.str.lower().str.replace(r"\s+", " ", regex=True).str.strip())
    ordre = df["date_publication"].astype(object).fillna("").astype(str).argsort()[::-1]
    df, norm = df.iloc[ordre], norm.iloc[ordre]
    avant = len(df)
    garde = ~norm.duplicated(keep="first")
    df = df[garde]
    journal.lignes_(jeu, "Doublons : même annonce republiée (mêmes caractéristiques, prix et texte), "
                         "on garde la plus récente", avant, len(df))

    # Same car reposted with a new text: same brand, model, year, exact mileage, fuel,
    # gearbox and price. Only when the mileage is known (an exact km makes it the same car).
    # Otherwise the same car could end up in both train and test (leakage).
    voiture = ["marque", "modele", "annee", "kilometrage_km", "carburant", "boite_vitesses", "prix_tnd"]
    norm = df[voiture].astype(str).apply(lambda c: c.str.lower().str.strip())
    avant = len(df)
    df = df[~(norm.duplicated(keep="first") & df["kilometrage_km"].notna())]
    journal.lignes_(jeu, "Quasi-doublons : même voiture republiée avec un autre texte (même marque, modèle, "
                         "année, kilométrage exact, carburant, boîte et prix), on garde la plus récente",
                    avant, len(df))
    return df


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    lire = lambda f: pd.read_csv(IN / f, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    S, K, Z = lire("scraping_tayara_2026.csv"), lire("kaggle_khlifi_2026.csv"), lire("kaggle_zayani_2024.csv")

    # one spelling per brand: the most frequent spelling of each lower-cased name
    toutes = pd.concat([S["marque"], K["marque"], Z["marque"]]).str.strip()
    toutes = toutes[toutes != ""]
    vocab = {}
    for low, grp in toutes.groupby(toutes.str.lower()):
        top = grp.value_counts().index[0]
        vocab[low] = top if top != low else top.title()

    journal = Journal()
    S = nettoyer(S, "scraping", journal, vocab_marques=vocab); S["source"] = "scraping"
    K = nettoyer(K, "khlifi", journal, vocab_marques=vocab); K["source"] = "khlifi"
    V = pd.concat([S, K], ignore_index=True)
    journal.lignes_("scraping + khlifi", "Fusion des deux jeux 2026", len(V), len(V))
    V = dedoublonner(V, "scraping + khlifi", journal)
    V = V.sort_values(["source", "date_publication"]).reset_index(drop=True)
    V["id"] = np.arange(1, len(V) + 1)

    Z = nettoyer(Z, "zayani", journal, annee_pub_fixe=2024, vocab_marques=vocab); Z["source"] = "zayani"
    Z = dedoublonner(Z, "zayani", journal).reset_index(drop=True)
    Z["id"] = np.arange(1, len(Z) + 1)

    # One spelling per model and per governorate (tunis -> Tunis, Gt -> GT, Pick up -> Pick Up):
    # same key once lower-cased without spaces / hyphens / dots, most frequent spelling wins.
    # Found during the EDA (03.4); it changes values only, never rows.
    for col in ["modele", "gouvernorat"]:
        tout = pd.concat([V[col], Z[col]]).dropna()
        cle = lambda s: s.str.lower().str.replace(r"[\s\-_.]", "", regex=True)
        canon = tout.groupby(cle(tout)).agg(lambda x: x.value_counts().index[0])
        for nom, d in [("scraping + khlifi", V), ("zayani", Z)]:
            avant = d[col].copy()
            ok = d[col].notna()
            d.loc[ok, col] = cle(d.loc[ok, col]).map(canon)
            journal.valeurs(nom, f"{col} : une seule orthographe (tunis -> Tunis, Gt -> GT)",
                            (avant != d[col])[ok].sum(), len(d))

    for col in ["annee", "annee_publication"]:
        V[col] = V[col].astype("Int64"); Z[col] = Z[col].astype("Int64")
    V["kilometrage_km"] = V["kilometrage_km"].round().astype("Int64")
    Z["kilometrage_km"] = Z["kilometrage_km"].round().astype("Int64")
    V["prix_tnd"] = V["prix_tnd"].round().astype("Int64")
    Z["prix_tnd"] = Z["prix_tnd"].round().astype("Int64")

    V[SORTIE].to_csv(OUT / "voitures_2026_nettoye.csv", index=False, encoding="utf-8-sig")
    Z[[c for c in SORTIE if c not in ("titre", "description")]].to_csv(
        OUT / "zayani_2024_nettoye.csv", index=False, encoding="utf-8-sig")
    log = pd.DataFrame(journal.lignes)
    log.to_csv(OUT / "journal_nettoyage.csv", index=False, encoding="utf-8-sig")

    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 110)
    print(log[["jeu", "regle", "lignes_avant", "lignes_apres", "lignes_supprimees", "valeurs_modifiees"]].to_string())
    for nom, d in [("voitures_2026_nettoye", V), ("zayani_2024_nettoye", Z)]:
        print(f"\n{nom}: {len(d)} lignes")
        cols = ["marque", "modele", "annee", "kilometrage_km", "carburant", "boite_vitesses",
                "cylindree_l", "puissance_fiscale_cv", "carrosserie", "couleur", "etat", "gouvernorat", "prix_tnd"]
        print(d[cols].isna().sum().to_string())


if __name__ == "__main__":
    main()
