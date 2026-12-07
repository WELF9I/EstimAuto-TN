"""Full collection of used-car ads from tayara.tn (Step 03.1, raw data).

Two phases, both resumable at the exact point where they stopped:
  1. index   - walk every listing page of the "Voitures" category and store each ad id.
  2. details - open each indexed ad page and store everything the page says about the car.

All state lives in one SQLite file, committed after every page / every ad, so a network
cut, a crash or Ctrl+C loses at most the request in flight. Re-running the same command
continues from there.

Rules applied (see README.md, "Sources et licences"):
- robots.txt is read at start-up and every URL is checked against it.
- Polite pace: random delay between requests plus occasional long pauses, one request at a
  time, exponential backoff that honours Retry-After. If the site starts refusing us
  (429/403/challenge page) the script backs off and finally stops; it never tries to evade.
- Only vehicle-related fields are stored. No seller data at all (name, phone, e-mail,
  account ids, seller type), and phone numbers / e-mails inside the title or description
  are masked. Tayara's ad id is kept only as the technical key of the working database
  (resume, no duplicates); the exported dataset numbers the ads 1, 2, 3, ...
- Nothing is filtered or cleaned here: inconsistent values are kept as published (Step 03.2).

Usage (from the repo root):
    python src/scraping/tayara_scraper.py run                 # index + details, resumable
    python src/scraping/tayara_scraper.py index --max-pages 1
    python src/scraping/tayara_scraper.py details --max-ads 10
    python src/scraping/tayara_scraper.py status
    python src/scraping/tayara_scraper.py export              # CSV + JSONL in data/raw/
"""

import argparse
import csv
import fcntl
import json
import logging
import math
import random
import re
import signal
import sqlite3
import sys
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from urllib import robotparser

import requests

BASE = "https://www.tayara.tn"
LIST_URL = BASE + "/listing/c/v%C3%A9hicules/voitures/?page={page}"
ITEM_URL = BASE + "/item/{ad_id}/"
PAGE_SIZE = 30  # hits per listing page, observed on 2026-10-18

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
DEFAULT_DB = RAW_DIR / "tayara.sqlite"

# One consistent, realistic browser profile for the whole run (a real visitor does not
# change browser between two pages).
HEADERS = {
    "User-Agent": ("Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                   "(KHTML, like Gecko) Chrome/130.0.0.0 Safari/537.36"),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8",
    "Accept-Language": "fr-TN,fr;q=0.9,ar-TN;q=0.8,ar;q=0.7,en;q=0.6",
    "Accept-Encoding": "gzip, deflate",
    "Upgrade-Insecure-Requests": "1",
    "Sec-Fetch-Dest": "document",
    "Sec-Fetch-Mode": "navigate",
    "Sec-Fetch-Site": "same-origin",
}

NEXT_DATA_RE = re.compile(r'<script id="__NEXT_DATA__"[^>]*>(.*?)</script>', re.S)
# Tunisian numbers: 8 digits (optionally +216 / 00216), separators allowed between digits
PHONE_RE = re.compile(r"(?<!\d)(?:(?:\+|00)216[\s.\-]?)?[2-9]\d(?:[\s.\-]?\d){6}(?!\d)")
EMAIL_RE = re.compile(r"[\w.+\-]+@[\w\-]+\.[\w.\-]+")

# "Critères" labels of the ad page -> dataset column names. A label not listed here
# (a criterion the site might add later) is still collected, as its snake_case name.
PARAM_COLUMNS = {
    "Marque": "brand",
    "Modèle": "model",
    "Année": "year",
    "Kilométrage": "mileage_km",
    "Carburant": "fuel",
    "Boite": "gearbox",
    "Cylindrée": "engine_size",
    "Puissance fiscale": "fiscal_power_cv",
    "Type de carrosserie": "body_type",
    "Couleur du véhicule": "color",
    "Etat du véhicule": "condition",
}
# Dataset columns, in export order ("id" = 1, 2, 3, ... is added at export).
# Deliberately not stored: Tayara's url and ad id (technical key of the DB only),
# category / subCategoryId (constant), level (paid promotion), state (site code),
# sold / deleted (only used to mark removed ads as "gone"), and every seller field.
# image_urls is kept only for a later course (semester 2); this project never uses
# images and drops the column in Step 03.2, before any training.
RECORD_FIELDS = [*PARAM_COLUMNS.values(), "price_tnd", "governorate", "delegation",
                 "published_on", "title", "description", "n_images", "image_urls"]

log = logging.getLogger("tayara")


class Blocked(Exception):
    """The site refuses our requests (rate limit, forbidden or challenge page)."""


class Gone(Exception):
    """The ad no longer exists (sold and removed, or deleted)."""


class Interrupted(Exception):
    """Stop requested before the request completed; nothing is saved for it."""


# --------------------------------------------------------------------------- storage

SCHEMA = """
CREATE TABLE IF NOT EXISTS ads_index (
    ad_id         TEXT PRIMARY KEY,
    first_seen_at TEXT NOT NULL,
    last_seen_at  TEXT NOT NULL,
    list_page     INTEGER,
    is_premium    INTEGER DEFAULT 0
);
CREATE TABLE IF NOT EXISTS ads (
    ad_id       TEXT PRIMARY KEY,
    status      TEXT NOT NULL,          -- ok | gone | error
    http_status INTEGER,
    attempts    INTEGER NOT NULL DEFAULT 0,
    scraped_at  TEXT NOT NULL,
    data_json   TEXT                    -- sanitised record (see build_record)
);
CREATE TABLE IF NOT EXISTS errors (
    id      INTEGER PRIMARY KEY AUTOINCREMENT,
    at      TEXT NOT NULL,
    stage   TEXT NOT NULL,              -- index | details
    target  TEXT NOT NULL,              -- page number or ad id
    message TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS progress (
    key   TEXT PRIMARY KEY,
    value TEXT
);
"""


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def open_db(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    db.execute("PRAGMA journal_mode=WAL")   # crash-safe, a commit is durable once returned
    db.execute("PRAGMA synchronous=FULL")
    db.executescript(SCHEMA)
    return db


def get_progress(db, key, default=None):
    row = db.execute("SELECT value FROM progress WHERE key = ?", (key,)).fetchone()
    return row[0] if row else default


def set_progress(db, key, value):
    db.execute("INSERT INTO progress(key, value) VALUES(?, ?) "
               "ON CONFLICT(key) DO UPDATE SET value = excluded.value", (key, str(value)))


def log_error(db, stage, target, message):
    db.execute("INSERT INTO errors(at, stage, target, message) VALUES(?, ?, ?, ?)",
               (now(), stage, str(target), message[:1000]))
    db.commit()
    log.warning("%s %s: %s", stage, target, message)


# --------------------------------------------------------------------------- HTTP

class PoliteClient:
    """One browser-like session with human-paced, resilient requests."""

    def __init__(self, min_delay, max_delay, stop, max_blocks=6):
        self.stop = stop
        self.session = requests.Session()
        self.session.headers.update(HEADERS)
        self.min_delay, self.max_delay = min_delay, max_delay
        self.max_blocks = max_blocks
        self.blocks_in_a_row = 0
        self.requests_done = 0
        self.next_long_pause = random.randint(40, 80)
        self.last_url = None
        # Read robots.txt with our own session: the site answers 403 to Python's default
        # user agent, which robotparser would wrongly turn into "everything disallowed".
        self.robots = robotparser.RobotFileParser(BASE + "/robots.txt")
        resp = self.session.get(BASE + "/robots.txt", timeout=(10, 40))
        resp.raise_for_status()
        self.robots.parse(resp.text.splitlines())

    def sleep(self, seconds):
        """Sleep, but wake up early if a stop is requested."""
        end = time.monotonic() + seconds
        while not self.stop.stop and time.monotonic() < end:
            time.sleep(min(1.0, end - time.monotonic()))
        if self.stop.stop:
            raise Interrupted()

    def pause(self):
        self.sleep(random.uniform(self.min_delay, self.max_delay))
        if self.requests_done >= self.next_long_pause:   # a reader also takes breaks
            pause = random.uniform(30, 90)
            log.info("long pause %.0f s", pause)
            self.sleep(pause)
            self.next_long_pause = self.requests_done + random.randint(40, 80)

    def get_next_data(self, url):
        """GET a page and return its __NEXT_DATA__ pageProps, retrying through outages."""
        if not self.robots.can_fetch(HEADERS["User-Agent"], url):
            raise PermissionError(f"robots.txt disallows {url}")
        network_wait, server_errors = 15, 0
        while True:
            self.pause()
            headers = {"Referer": self.last_url} if self.last_url else {}
            try:
                resp = self.session.get(url, headers=headers, timeout=(10, 40))
            except (requests.ConnectionError, requests.Timeout,
                    requests.exceptions.ChunkedEncodingError) as exc:
                # Internet cut or site unreachable: wait and retry forever, nothing is lost
                log.warning("network problem (%s), retrying in %d s", type(exc).__name__, network_wait)
                self.sleep(network_wait + random.uniform(0, 5))
                network_wait = min(network_wait * 2, 300)
                continue
            self.requests_done += 1

            if resp.status_code in (404, 410):
                raise Gone(f"HTTP {resp.status_code}")
            if resp.status_code in (403, 429) or resp.status_code == 503 and "Retry-After" in resp.headers:
                self._back_off(resp)
                continue
            if resp.status_code >= 500:
                server_errors += 1
                if server_errors >= 4:
                    raise RuntimeError(f"HTTP {resp.status_code} after {server_errors} tries")
                self.sleep(20 * server_errors + random.uniform(0, 10))
                continue
            resp.raise_for_status()

            match = NEXT_DATA_RE.search(resp.text)
            if not match:   # an HTML page without app data is most likely a challenge page
                self._back_off(resp)
                continue
            self.blocks_in_a_row = 0
            self.last_url = url
            return json.loads(match.group(1))["props"]["pageProps"]

    def _back_off(self, resp):
        self.blocks_in_a_row += 1
        if self.blocks_in_a_row > self.max_blocks:
            raise Blocked(f"site refused {self.blocks_in_a_row} requests in a row "
                          f"(last HTTP {resp.status_code}); stopping politely")
        retry_after = resp.headers.get("Retry-After", "")
        wait = int(retry_after) if retry_after.isdigit() else 60 * 2 ** (self.blocks_in_a_row - 1)
        wait = min(wait, 1800) + random.uniform(0, 30)
        log.warning("HTTP %s, backing off %.0f s (%d/%d)", resp.status_code, wait,
                    self.blocks_in_a_row, self.max_blocks)
        self.sleep(wait)


# --------------------------------------------------------------------------- parsing

def mask_personal(text):
    if not isinstance(text, str):
        return text
    return EMAIL_RE.sub("[EMAIL]", PHONE_RE.sub("[PHONE]", text))


def column_name(label):
    """Dataset column for a "Critères" label (snake_case for labels we do not know yet)."""
    if label in PARAM_COLUMNS:
        return PARAM_COLUMNS[label]
    ascii_label = unicodedata.normalize("NFKD", label).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "_", ascii_label.lower()).strip("_")


def build_record(props):
    """Keep only the vehicle-related fields of the ad page."""
    ad = props.get("adDetails")
    if not ad or ad.get("sold") or ad.get("deleted"):  # the page exists but the ad was removed
        raise Gone("HTTP 200")
    # every characteristic shown in the "Critères" block, whatever its label
    record = {column_name(p["label"]): p.get("value") for p in ad.get("adParams") or [] if p.get("label")}
    record.update({
        "price_tnd": ad.get("price"),
        "governorate": (ad.get("location") or {}).get("governorate"),
        "delegation": (ad.get("location") or {}).get("delegation"),
        "published_on": ad.get("publishedOn"),
        "title": mask_personal(ad.get("title")),
        "description": mask_personal(ad.get("description")),
        "n_images": len(ad.get("images") or []),
        "image_urls": ad.get("images") or [],
    })
    return record


# --------------------------------------------------------------------------- phases

class StopFlag:
    """Ctrl+C / kill: finish the current request, commit, exit cleanly."""

    def __init__(self):
        self.stop = False
        signal.signal(signal.SIGINT, self._handler)
        signal.signal(signal.SIGTERM, self._handler)

    def _handler(self, *_):
        if self.stop:
            sys.exit(1)
        self.stop = True
        log.info("stop requested: finishing the current request, then saving (Ctrl+C again to force)")


def run_index(db, client, stop, max_pages=None, refresh=False):
    if refresh:
        set_progress(db, "index_next_page", 1)
        set_progress(db, "index_complete", "")
        db.commit()
    if get_progress(db, "index_complete"):
        log.info("index already complete (%s); use --refresh to re-scan for new ads",
                 get_progress(db, "index_complete"))
        return
    page = int(get_progress(db, "index_next_page", 1))
    done_pages = 0
    while not stop.stop and (max_pages is None or done_pages < max_pages):
        try:
            props = client.get_next_data(LIST_URL.format(page=page))
        except Interrupted:
            break
        except (RuntimeError, Gone) as exc:
            log_error(db, "index", page, f"{type(exc).__name__}: {exc}")
            page += 1                      # the refresh pass will catch ads of a skipped page
            set_progress(db, "index_next_page", page)
            db.commit()
            continue
        listing = props.get("searchedListingsAction") or {}
        hits = [(h, 0) for h in listing.get("newHits") or []]
        hits += [(h, 1) for h in listing.get("premiumHits") or []]
        total = listing.get("totalHitsCount") or 0
        last_page = math.ceil(total / PAGE_SIZE) if total else None
        if not listing.get("newHits") or (last_page and page > last_page + 1):
            set_progress(db, "index_complete", now())
            db.commit()
            log.info("index complete: last page %d, site announces %s ads", page - 1, total)
            return
        ts = now()
        for hit, premium in hits:
            db.execute("""INSERT INTO ads_index(ad_id, first_seen_at, last_seen_at, list_page, is_premium)
                          VALUES(?, ?, ?, ?, ?)
                          ON CONFLICT(ad_id) DO UPDATE SET last_seen_at = excluded.last_seen_at""",
                       (hit["id"], ts, ts, page, premium))
        page += 1
        done_pages += 1
        set_progress(db, "index_next_page", page)
        set_progress(db, "site_total_announced", total)
        db.commit()
        n = db.execute("SELECT COUNT(*) FROM ads_index").fetchone()[0]
        log.info("index page %d/%s: %d hits, %d unique ads indexed", page - 1, last_page, len(hits), n)


def run_details(db, client, stop, max_ads=None, max_attempts=3):
    todo = [r[0] for r in db.execute(
        """SELECT i.ad_id FROM ads_index i LEFT JOIN ads a ON a.ad_id = i.ad_id
           WHERE a.ad_id IS NULL OR (a.status = 'error' AND a.attempts < ?)
           ORDER BY i.list_page, i.first_seen_at""", (max_attempts,))]
    if max_ads is not None:
        todo = todo[:max_ads]
    log.info("details: %d ads to fetch", len(todo))
    for k, ad_id in enumerate(todo, 1):
        if stop.stop:
            break
        attempts = (db.execute("SELECT attempts FROM ads WHERE ad_id = ?", (ad_id,)).fetchone() or [0])[0] + 1
        status, http_status, data = "ok", 200, None
        try:
            data = json.dumps(build_record(client.get_next_data(ITEM_URL.format(ad_id=ad_id))),
                              ensure_ascii=False)
        except Interrupted:
            break
        except Gone as exc:
            status, http_status = "gone", int(str(exc).split()[-1])
        except Blocked:
            raise
        except Exception as exc:  # one bad ad must not stop the collection
            status, http_status = "error", None
            log_error(db, "details", ad_id, f"{type(exc).__name__}: {exc}")
        db.execute("""INSERT INTO ads(ad_id, status, http_status, attempts, scraped_at, data_json)
                      VALUES(?, ?, ?, ?, ?, ?)
                      ON CONFLICT(ad_id) DO UPDATE SET status = excluded.status,
                        http_status = excluded.http_status, attempts = excluded.attempts,
                        scraped_at = excluded.scraped_at, data_json = excluded.data_json""",
                   (ad_id, status, http_status, attempts, now(), data))
        db.commit()
        log.info("details %d/%d: %s %s", k, len(todo), ad_id, status)


# --------------------------------------------------------------------------- reporting

def export(db, out_dir):
    rows = [json.loads(r[0]) for r in db.execute(
        "SELECT data_json FROM ads WHERE status = 'ok' ORDER BY scraped_at")]
    if not rows:
        log.info("nothing to export yet")
        return
    stamp = datetime.now().strftime("%Y%m%d")
    out_dir.mkdir(parents=True, exist_ok=True)
    # Known columns first, then any criterion the site added later (sorted)
    new_criteria = sorted({k for r in rows for k in r} - set(RECORD_FIELDS))
    cols = ["id", *RECORD_FIELDS[:len(PARAM_COLUMNS)], *new_criteria, *RECORD_FIELDS[len(PARAM_COLUMNS):]]
    rows = [{c: (i if c == "id" else r.get(c)) for c in cols} for i, r in enumerate(rows, 1)]

    jsonl = out_dir / f"tayara_ads_{stamp}.jsonl"
    with open(jsonl, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    out_csv = out_dir / f"tayara_ads_{stamp}.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        for r in rows:
            writer.writerow({**r, "image_urls": " ".join(r["image_urls"] or [])})  # space-separated
    log.info("exported %d ads, %d columns to %s and %s", len(rows), len(cols), out_csv.name, jsonl.name)


def status(db):
    q = lambda sql: db.execute(sql).fetchall()
    print("site total announced :", get_progress(db, "site_total_announced"))
    print("index next page      :", get_progress(db, "index_next_page", 1),
          "| complete:", get_progress(db, "index_complete") or "no")
    print("ads indexed          :", q("SELECT COUNT(*) FROM ads_index")[0][0])
    print("details by status    :", dict(q("SELECT status, COUNT(*) FROM ads GROUP BY status")))
    print("ads still to fetch   :", q("""SELECT COUNT(*) FROM ads_index i LEFT JOIN ads a
                                         ON a.ad_id = i.ad_id WHERE a.ad_id IS NULL""")[0][0])
    print("errors logged        :", q("SELECT COUNT(*) FROM errors")[0][0])


# --------------------------------------------------------------------------- CLI

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["run", "index", "details", "status", "export"])
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--max-pages", type=int, help="index: stop after N listing pages")
    parser.add_argument("--max-ads", type=int, help="details: stop after N ads")
    parser.add_argument("--refresh", action="store_true", help="index: re-scan from page 1 for new ads")
    parser.add_argument("--min-delay", type=float, default=2.5)
    parser.add_argument("--max-delay", type=float, default=6.0)
    args = parser.parse_args()

    log_dir = args.db.parent / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(),
                                  logging.FileHandler(log_dir / f"scrape_{datetime.now():%Y%m%d}.log",
                                                      encoding="utf-8")])
    db = open_db(args.db)
    if args.command == "status":
        return status(db)
    if args.command == "export":
        return export(db, args.db.parent)

    # Single instance per database: a second copy exits at once
    lock_file = open(args.db.with_suffix(".lock"), "w")
    try:
        fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        log.info("another scraper is already running on %s; nothing to do", args.db.name)
        return

    stop = StopFlag()
    client = PoliteClient(args.min_delay, args.max_delay, stop)
    try:
        if args.command in ("run", "index"):
            run_index(db, client, stop, args.max_pages, args.refresh)
        if args.command in ("run", "details") and not stop.stop:
            run_details(db, client, stop, args.max_ads)
        left = db.execute("""SELECT COUNT(*) FROM ads_index i LEFT JOIN ads a ON a.ad_id = i.ad_id
                             WHERE a.ad_id IS NULL""").fetchone()[0]
        if args.command == "run" and not stop.stop and left == 0 and get_progress(db, "index_complete"):
            export(db, args.db.parent)     # one command from start to dataset files
    except Blocked as exc:
        log.error("%s. Progress is saved; re-run the same command later to resume.", exc)
    finally:
        db.commit()
        db.close()
        status(open_db(args.db))


if __name__ == "__main__":
    main()
