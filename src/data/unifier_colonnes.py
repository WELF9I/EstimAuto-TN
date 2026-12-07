"""Give the 3 raw datasets the same French column names (Step 03.2, before cleaning).

Inputs (raw, never modified):
    data/raw/tayara_ads_20261019.csv         our tayara.tn scrape
    data/raw/kaggle/voitures_masked.csv      Kaggle "Tunisia Car Prices" (Khlifi), phones masked
    data/raw/kaggle/TN_used_cars_data.csv    Kaggle "Tunisian Used Cars Data" (Zayani)

Outputs (same rows, same values, only the column names and order change):
    data/raw/unifie/scraping_tayara_2026.csv
    data/raw/unifie/kaggle_khlifi_2026.csv
    data/raw/unifie/kaggle_zayani_2024.csv

Nothing is cleaned here. The only change to values: phone numbers and e-mails written
in Khlifi's title/description are masked as [PHONE]/[EMAIL] (personal data, never stored).

Standard library only (no pandas/openpyxl needed). Run from the repo root:
    python src/data/unifier_colonnes.py
"""
import csv
import html
import re
import zipfile
from pathlib import Path

RAW = Path("data/raw")
OUT = RAW / "unifie"

# Unified column order. A file only gets the columns it actually has.
ORDRE = [
    "id", "marque", "modele", "annee", "kilometrage_km", "carburant", "boite_vitesses",
    "cylindree", "puissance_fiscale_cv", "carrosserie", "couleur", "etat", "prix_tnd",
    "gouvernorat", "delegation", "date_publication", "anciennete_annonce", "titre",
    "description", "categorie", "nb_images", "urls_images",
]

# original name -> unified French name, one dict per file
RENOMMAGE = {
    "scraping": {
        "id": "id", "brand": "marque", "model": "modele", "year": "annee",
        "mileage_km": "kilometrage_km", "fuel": "carburant", "gearbox": "boite_vitesses",
        "engine_size": "cylindree", "fiscal_power_cv": "puissance_fiscale_cv",
        "body_type": "carrosserie", "color": "couleur", "condition": "etat",
        "price_tnd": "prix_tnd", "governorate": "gouvernorat", "delegation": "delegation",
        "published_on": "date_publication", "title": "titre", "description": "description",
        "n_images": "nb_images", "image_urls": "urls_images",
    },
    "khlifi": {
        "titre": "titre", "prix": "prix_tnd", "description": "description",
        "date_publication": "date_publication", "gouvernorat": "gouvernorat",
        "delegation": "delegation", "categorie": "categorie", "marque": "marque",
        "modele": "modele", "annee": "annee", "kilometrage": "kilometrage_km",
        "boite": "boite_vitesses", "carburant": "carburant", "carrosserie": "carrosserie",
        "cylindree": "cylindree", "puissance_fiscale": "puissance_fiscale_cv",
        "couleur": "couleur", "etat": "etat",
    },
    "zayani": {
        "location": "gouvernorat",
        # relative text ("3 months ago"), not a date: kept under its own name
        "time_posted": "anciennete_annonce",
        "Mileage": "kilometrage_km", "Vehicle_color": "couleur", "Price": "prix_tnd",
        "Vehicle_condition": "etat", "engine_size": "cylindree", "year": "annee",
        "gearbox": "boite_vitesses", "brand": "marque", "model": "modele",
        "car_body": "carrosserie", "fuel": "carburant",
        # values 3-15: this is the fiscal power (CV), not the real horsepower
        "horsepower": "puissance_fiscale_cv",
    },
}

# Same patterns as src/scraping/tayara_scraper.py
PHONE_RE = re.compile(r"(?<!\d)(?:(?:\+|00)216[\s.\-]?)?[2-9]\d(?:[\s.\-]?\d){6}(?!\d)")
EMAIL_RE = re.compile(r"[\w.+\-]+@[\w\-]+\.[\w.\-]+")


def mask_personal(text):
    return EMAIL_RE.sub("[EMAIL]", PHONE_RE.sub("[PHONE]", text or ""))


def read_xlsx(path):
    """Read the first sheet of an .xlsx as a list of dicts (strings), without openpyxl."""
    with zipfile.ZipFile(path) as z:
        shared = []
        if "xl/sharedStrings.xml" in z.namelist():
            xml = z.read("xl/sharedStrings.xml").decode("utf-8")
            for si in re.findall(r"<si>(.*?)</si>", xml, re.S):
                shared.append(html.unescape("".join(re.findall(r"<t[^>]*>(.*?)</t>", si, re.S))))
        sheet = z.read("xl/worksheets/sheet1.xml").decode("utf-8")

    def letters_to_index(col):
        n = 0
        for ch in col:
            n = n * 26 + ord(ch) - 64
        return n - 1

    table = []
    for row in re.findall(r"<row[^>]*>(.*?)</row>", sheet, re.S):
        values = {}
        for m in re.finditer(r'<c r="([A-Z]+)\d+"([^>]*?)(?:/>|>(.*?)</c>)', row, re.S):
            attrs, inner = m.group(2), m.group(3) or ""
            if 't="inlineStr"' in attrs:
                val = html.unescape("".join(re.findall(r"<t[^>]*>(.*?)</t>", inner, re.S)))
            else:
                v = re.search(r"<v>(.*?)</v>", inner, re.S)
                val = "" if not v else (shared[int(v.group(1))] if 't="s"' in attrs
                                        else html.unescape(v.group(1)))
            values[letters_to_index(m.group(1))] = val
        width = max(values) + 1 if values else 0
        table.append([values.get(i, "") for i in range(width)])
    header = table[0]
    return [dict(zip(header, r + [""] * (len(header) - len(r)))) for r in table[1:]]


def read_csv(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def unify(rows, mapping, name, mask=False):
    missing = set(rows[0]) - set(mapping)
    if missing:
        raise ValueError(f"{name}: columns without a unified name: {sorted(missing)}")
    cols = [c for c in ORDRE if c in mapping.values()]
    out = []
    for r in rows:
        u = {mapping[k]: v for k, v in r.items()}
        if mask:
            u["titre"] = mask_personal(u.get("titre"))
            u["description"] = mask_personal(u.get("description"))
        out.append(u)
    return cols, out


def write_csv(path, cols, rows):
    # utf-8-sig so Excel / LibreOffice open the accents correctly
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [
        ("scraping", read_csv(RAW / "tayara_ads_20261019.csv"), "scraping_tayara_2026.csv", False),
        ("khlifi", read_csv(RAW / "kaggle" / "voitures_masked.csv"), "kaggle_khlifi_2026.csv", True),
        ("zayani", read_csv(RAW / "kaggle" / "TN_used_cars_data.csv"), "kaggle_zayani_2024.csv", False),
    ]
    for name, rows, fname, mask in jobs:
        cols, out = unify(rows, RENOMMAGE[name], name, mask)
        write_csv(OUT / fname, cols, out)
        print(f"{fname}: {len(out)} rows x {len(cols)} columns")
        if mask:
            left = sum(bool(PHONE_RE.search(r["titre"]) or PHONE_RE.search(r["description"])) for r in out)
            print(f"  phone numbers left unmasked: {left}")


if __name__ == "__main__":
    main()
