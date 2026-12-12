"""Mask phone numbers and e-mails left in the text columns of data files that already exist.

    python src/data/masquer_telephones.py FILE [FILE ...]     # .csv, .jsonl or .xlsx, edited in place
    python src/data/masquer_telephones.py --verifier FILE ... # only counts what would be masked

Why: the first masking rule only knew Tunisian numbers (+216 / 00216 / 8 digits). Numbers written with
another country code (0033..., +49...) or as one long run of digits stayed in the ad texts. Personal data
is never stored in this project.

Only the text columns (titre / description / title) change, and only the matched numbers inside them:
same rows, same order, same values everywhere else. The cleaned datasets are NOT rebuilt, so the
60/20/20 split and every result stay exactly as they were.

MASQUES is the single definition of the patterns: tayara_scraper.py and unifier_colonnes.py use the
same ones.
"""
import csv
import json
import re
import sys
from pathlib import Path

# Applied in this order. A price or a mileage is never matched: they have at most 7 digits.
MASQUES = [
    # international: + or 00, then 9 to 15 digits, separators allowed (+33 6 12 34 56 78, 0049...)
    re.compile(r"(?<![\w+])(?:\+|00)[\s.\-]?\d(?:[\s.\-]?\d){8,14}(?!\d)"),
    # any run of 9 digits or more written without separator
    re.compile(r"(?<!\d)\d{9,}(?!\d)"),
    # national 10 digits starting with 0, in pairs (06 12 34 56 78, 06.12.34.56.78)
    re.compile(r"(?<!\d)0[1-9](?:[\s.\-]?\d{2}){4}(?!\d)"),
    # Tunisian: optional +216 / 00216, then 8 digits starting with 2-9, separators allowed
    re.compile(r"(?<!\d)(?:(?:\+|00)216[\s.\-]?)?[2-9]\d(?:[\s.\-]?\d){6}(?!\d)"),
]
EMAIL = re.compile(r"[\w.+\-]+@[\w\-]+\.[\w.\-]+")
COLONNES_TEXTE = ("titre", "description", "title")


def masquer(texte):
    """Returns (masked text, number of phone numbers and e-mails masked)."""
    if not isinstance(texte, str) or not texte:
        return texte, 0
    n = 0
    for motif in MASQUES:
        texte, k = motif.subn("[PHONE]", texte)
        n += k
    texte, k = EMAIL.subn("[EMAIL]", texte)
    return texte, n + k


def traiter_csv(chemin: Path, ecrire: bool):
    with open(chemin, encoding="utf-8-sig", newline="") as f:
        lecteur = csv.DictReader(f)
        colonnes, lignes = lecteur.fieldnames, list(lecteur)
    brut = chemin.read_bytes()
    bom = brut.startswith(b"\xef\xbb\xbf")
    fin = "\r\n" if brut.split(b"\n", 1)[0].endswith(b"\r") else "\n"      # keep the file's own line ending
    n = touchees = 0
    for r in lignes:
        avant = n
        for c in COLONNES_TEXTE:
            if c in r:
                r[c], k = masquer(r[c])
                n += k
        touchees += n > avant
    if ecrire and n:
        with open(chemin, "w", encoding="utf-8-sig" if bom else "utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=colonnes, lineterminator=fin)
            w.writeheader()
            w.writerows(lignes)
    return len(lignes), touchees, n


def traiter_jsonl(chemin: Path, ecrire: bool):
    lignes = [json.loads(x) for x in chemin.read_text(encoding="utf-8").split("\n") if x.strip()]
    n = touchees = 0
    for r in lignes:
        avant = n
        for c in COLONNES_TEXTE:
            if c in r:
                r[c], k = masquer(r[c])
                n += k
        touchees += n > avant
    if ecrire and n:
        chemin.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in lignes), encoding="utf-8")
    return len(lignes), touchees, n


def traiter_xlsx(chemin: Path, ecrire: bool):
    import openpyxl
    wb = openpyxl.load_workbook(chemin)
    ws = wb.worksheets[0]
    cols = [i for i, c in enumerate(next(ws.iter_rows(min_row=1, max_row=1)), 1) if c.value in COLONNES_TEXTE]
    n = touchees = 0
    for ligne in ws.iter_rows(min_row=2):
        avant = n
        for i in cols:
            cellule = ligne[i - 1]
            nouveau, k = masquer(cellule.value)
            if k:
                cellule.value = nouveau
                n += k
        touchees += n > avant
    if ecrire and n:
        wb.save(chemin)
    return ws.max_row - 1, touchees, n


def main():
    args = sys.argv[1:]
    ecrire = "--verifier" not in args
    fichiers = [Path(a) for a in args if not a.startswith("--")]
    if not fichiers:
        sys.exit(__doc__)
    for f in fichiers:
        traiter = {".csv": traiter_csv, ".jsonl": traiter_jsonl, ".xlsx": traiter_xlsx}[f.suffix.lower()]
        lignes, touchees, n = traiter(f, ecrire)
        print(f"{f}: {lignes} rows, {touchees} rows with something to mask, {n} numbers/e-mails"
              f" {'masked' if ecrire else 'found (nothing written)'}")


if __name__ == "__main__":
    main()
