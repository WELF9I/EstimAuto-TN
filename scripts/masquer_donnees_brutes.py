"""Build the PUBLISHED raw files from the private originals (run once, before publishing).

Personal data is never published. Sellers sometimes write their phone number:
  - in the title or description (masked as [PHONE] / [EMAIL]);
  - in a numeric field such as the price, the mileage or the fiscal power
    (e.g. price = 97381891). An 8-digit value starting with 2-9 that is not a multiple
    of 1000 is a phone number, not a price in millimes (45 000 000): it becomes [PHONE].
Nothing else is changed: same rows, same columns, same values.

Inputs (private, not in the repo):
    <private>/tayara_ads_20261019.xlsx   our tayara.tn scrape (text masked again here: Tunisian and foreign numbers)
    <private>/kaggle/voitures.csv        Kaggle "Tunisia Car Prices" (Khlifi), original
    <private>/kaggle/TN_used_cars_data.csv  Kaggle "Tunisian Used Cars Data" (Zayani), original
Outputs (published):
    data/raw/tayara_ads_20261019.csv
    data/raw/kaggle/voitures_masked.csv
    data/raw/kaggle/TN_used_cars_data.csv

Run from the repo root:  python scripts/masquer_donnees_brutes.py <private raw folder>
"""
import csv
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "data"))
from masquer_telephones import masquer as masquer_texte  # noqa: E402
from unifier_colonnes import read_csv, read_xlsx  # noqa: E402

NUM_PHONE_RE = re.compile(r"(?:\+?216)?[2-9]\d{7}")

# numeric columns of each file where a phone number can hide
NUMERIQUES = {
    "tayara": ["price_tnd", "mileage_km", "fiscal_power_cv", "engine_size", "year"],
    "khlifi": ["prix", "kilometrage", "puissance_fiscale", "cylindree", "annee"],
    "zayani": ["Price", "Mileage", "horsepower", "engine_size", "year"],
}
TEXTES = {"tayara": ["title", "description"], "khlifi": ["titre", "description"], "zayani": []}


def masquer_nombre(v):
    s = re.sub(r"[\s.\-]", "", re.sub(r"\.0$", "", str(v).strip()))
    if NUM_PHONE_RE.fullmatch(s) and int(s[-8:]) % 1000 != 0:
        return "[PHONE]", True
    return v, False


def masquer(rows, jeu):
    n_txt = n_num = 0
    for r in rows:
        for c in TEXTES[jeu]:
            new = masquer_texte(r[c] or "")[0]
            n_txt += new != (r[c] or "")
            r[c] = new
        for c in NUMERIQUES[jeu]:
            r[c], changed = masquer_nombre(r[c])
            n_num += changed
    return n_txt, n_num


def ecrire(path, rows, encoding):
    with open(path, "w", encoding=encoding, newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    prive = Path(sys.argv[1])
    out = Path("data/raw")
    (out / "kaggle").mkdir(parents=True, exist_ok=True)
    jobs = [
        ("tayara", read_xlsx(prive / "tayara_ads_20261019.xlsx"), out / "tayara_ads_20261019.csv"),
        ("khlifi", read_csv(prive / "kaggle" / "voitures.csv"), out / "kaggle" / "voitures_masked.csv"),
        ("zayani", read_csv(prive / "kaggle" / "TN_used_cars_data.csv"), out / "kaggle" / "TN_used_cars_data.csv"),
    ]
    for jeu, rows, path in jobs:
        n_txt, n_num = masquer(rows, jeu)
        ecrire(path, rows, "utf-8")
        print(f"{path}: {len(rows)} rows | texts masked: {n_txt} | numeric phone values masked: {n_num}")


if __name__ == "__main__":
    main()
