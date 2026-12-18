"""Find a target company's filed accounts on Companies House.

Lists accounts filings so you can open the right document and read revenue and
EBITDA yourself. It never extracts or estimates any figures.

Single company:  python src/find_accounts.py "Dairy Crest" --before 2019-02-22
Known number:    python src/find_accounts.py --number 12345678 --before 2019-02-22
Shortlist:       python src/find_accounts.py --shortlist
"""

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from datetime import date
from pathlib import Path
from urllib.parse import urlencode

import requests
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / "data" / "cache"
CANDIDATES_PATH = ROOT / "data" / "candidates.csv"
LOOKUP_PATH = ROOT / "outputs" / "accounts_lookup.csv"

API_BASE = "https://api.company-information.service.gov.uk"
DOC_BASE = "https://find-and-update.company-information.service.gov.uk"
USER_AGENT = "buyer-universe-agent/0.1 (personal student project)"

# Limit is 600 requests per 5 minutes (2 per second); 0.6 s keeps us under it.
SECONDS_BETWEEN_CALLS = 0.6
DEFAULT_429_WAIT = 60

# Accounts types that may leave out the profit and loss account.
NO_PNL_HINTS = ("micro", "abridged", "dormant", "filleted", "total-exemption", "small")

# Accounts that do not cover a full financial year by design.
NON_ANNUAL_TYPES = ("interim", "initial")
# A normal year is 364-371 days (52/53-week years end on a set weekday).
SHORT_PERIOD_DAYS = 340

CHOSEN_BASIS = "latest period ended before announce_date"

MAX_MATCHES = 5


class ApiError(Exception):
    """A problem worth showing the user; fatal=True means stop the whole run."""

    def __init__(self, message: str, fatal: bool = False):
        super().__init__(message)
        self.fatal = fatal


# ---------- API access with caching ----------

def load_api_key() -> str:
    load_dotenv(ROOT / ".env")
    key = os.getenv("COMPANIES_HOUSE_API_KEY", "").strip()
    if not key:
        raise ApiError(
            "COMPANIES_HOUSE_API_KEY is not set. Add it to .env "
            "(see .env.example) and run again.", fatal=True)
    return key


def cache_file(url: str, params: dict) -> Path:
    """Same URL + same params -> same file name, so repeat calls hit the cache."""
    full = url + "?" + urlencode(sorted(params.items()))
    return CACHE_DIR / (hashlib.sha256(full.encode()).hexdigest() + ".json")


def get_json(path: str, params: dict) -> dict:
    url = API_BASE + path
    cached = cache_file(url, params)
    if cached.exists():
        return json.loads(cached.read_text())["response"]

    key = load_api_key()
    for attempt in (1, 2):
        time.sleep(SECONDS_BETWEEN_CALLS)
        try:
            # Basic auth: the key is the username, the password is blank.
            r = requests.get(url, params=params, auth=(key, ""),
                             headers={"User-Agent": USER_AGENT}, timeout=30)
        except requests.RequestException as e:
            raise ApiError(f"Could not reach Companies House: {e}", fatal=True)

        if r.status_code == 429 and attempt == 1:
            wait = int(r.headers.get("Retry-After", DEFAULT_429_WAIT))
            print(f"  Rate limit hit (HTTP 429). Waiting {wait} s, then retrying once...")
            time.sleep(wait)
            continue
        break

    if r.status_code == 429:
        raise ApiError("Still rate-limited after retrying. Wait 5 minutes and run "
                       "again; cached results will be reused.", fatal=True)
    if r.status_code in (401, 403):
        raise ApiError(f"HTTP {r.status_code}: Companies House rejected the API key. "
                       "Check it is a REST API key for the live service.", fatal=True)
    if r.status_code == 404:
        raise ApiError(f"HTTP 404: nothing found at {path}. Check the company number.")
    if r.status_code != 200:
        raise ApiError(f"HTTP {r.status_code} from {path}: {r.text[:200]}")

    data = r.json()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cached.write_text(json.dumps({"url": url, "params": params, "response": data}, indent=2))
    return data


# ---------- Companies House lookups ----------

def search_companies(name: str) -> list[dict]:
    data = get_json("/search/companies", {"q": name, "items_per_page": MAX_MATCHES})
    return [{
        "number": item.get("company_number", ""),
        "name": item.get("title", ""),
        "status": item.get("company_status", ""),
        "created": item.get("date_of_creation", ""),
        "address": item.get("address_snippet", ""),
    } for item in data.get("items", [])[:MAX_MATCHES]]


def get_accounts_filings(number: str) -> list[dict]:
    """All accounts filings, newest period first. Pages through if there are >100."""
    items, start = [], 0
    while True:
        data = get_json(f"/company/{number}/filing-history",
                        {"category": "accounts", "items_per_page": 100, "start_index": start})
        page = data.get("items", [])
        items += page
        start += len(page)
        if not page or start >= data.get("total_count", 0):
            break
    filings = [describe_filing(number, item) for item in items]
    add_period_lengths(filings)
    return sorted(filings, key=lambda f: (f["period_end"], f["filed_on"]), reverse=True)


def is_non_annual(filing: dict) -> bool:
    return any(t in filing["accounts_type"] for t in NON_ANNUAL_TYPES)


def add_period_lengths(filings: list[dict]) -> None:
    """Set period_days: days from the previous annual period end (None if unknown).

    Filings only give the period END, so length is measured from the period before.
    """
    ends = sorted({f["period_end"] for f in filings if f["period_end"] and not is_non_annual(f)})
    previous = dict(zip(ends[1:], ends))
    for f in filings:
        prev = None if is_non_annual(f) else previous.get(f["period_end"])
        f["period_days"] = ((date.fromisoformat(f["period_end"]) - date.fromisoformat(prev)).days
                            if prev else None)


def describe_filing(number: str, item: dict) -> dict:
    # The type is coded in the description, e.g. "accounts-with-accounts-type-group"
    # or "accounts-amended-with-accounts-type-full" for a corrected filing.
    desc = item.get("description", "")
    accounts_type = ""
    for prefix, suffix in (("accounts-with-accounts-type-", ""),
                           ("accounts-amended-with-accounts-type-", " (amended)")):
        if desc.startswith(prefix):
            accounts_type = desc[len(prefix):] + suffix
    txn = item.get("transaction_id", "")
    return {
        "filed_on": item.get("date", ""),
        "period_end": item.get("description_values", {}).get("made_up_date", ""),
        "accounts_type": accounts_type or f"({desc or 'not given'})",
        "link": f"{DOC_BASE}/company/{number}/filing-history/{txn}/document?format=pdf&download=0"
                if txn else "",
    }


def pick_accounts_before(filings: list[dict], before: str) -> tuple[dict | None, list[str]]:
    """Latest full-year accounts whose period ended before `before`.

    The filing date does not affect the choice; accounts filed after `before` are
    still picked and flagged by the caller. Interim and short-period accounts are
    skipped, and each skip is returned as a note.
    ISO dates (YYYY-MM-DD) compare correctly as plain strings.
    """
    notes = []
    for f in filings:  # already newest period first
        if not f["period_end"] or f["period_end"] >= before:
            continue
        if is_non_annual(f):
            notes.append(f"skipped {f['accounts_type']} accounts to {f['period_end']}")
        elif f["period_days"] is not None and f["period_days"] < SHORT_PERIOD_DAYS:
            notes.append(f"skipped short period to {f['period_end']} ({f['period_days']} days)")
        else:
            return f, notes
    return None, notes


def unfiled_period_note(number: str, before: str) -> str:
    """Use the company profile to spot a period that ended before `before` but is unfiled.

    The profile describes the company today, so this only matters for recent deals.
    """
    accounts = get_json(f"/company/{number}", {}).get("accounts", {})
    last = accounts.get("last_accounts", {}).get("made_up_to", "")
    next_end = accounts.get("next_made_up_to", "")
    if next_end and next_end < before:
        return f"period ended {next_end} not filed yet (last filed accounts to {last or '?'})"
    return ""


def choice_warnings(best: dict | None, before: str, notes: list[str], unfiled: str) -> list[str]:
    warnings = list(notes)
    if best is None:
        warnings.insert(0, f"no full-year accounts with a period ending before {before}")
    else:
        if best["filed_on"] >= before:
            warnings.append(f"filed {best['filed_on']}, after the announcement")
        if pnl := pnl_warning(best["accounts_type"]):
            warnings.append(pnl)
    if unfiled:
        warnings.append(unfiled)
    return warnings


def pnl_warning(accounts_type: str) -> str:
    if any(hint in accounts_type for hint in NO_PNL_HINTS):
        return (f"'{accounts_type}' accounts may not include a profit and loss account; "
                "revenue and EBITDA may be missing.")
    return ""


# ---------- Single-company mode ----------

def run_single(name: str | None, number: str | None, before: str | None) -> None:
    if not number:
        matches = search_companies(name)
        if not matches:
            raise ApiError(f"No companies found for '{name}'. Try a shorter or different name.")
        print(f"Top {len(matches)} matches for '{name}':")
        for i, m in enumerate(matches, 1):
            print(f"  {i}. {m['number']}  {m['name']}  [{m['status']}]  "
                  f"created {m['created'] or '?'}  {m['address']}")
        number = matches[0]["number"]
        print(f"\nShowing accounts for match 1 ({number}). If that is the wrong "
              f"company, re-run with --number.\n")

    filings = get_accounts_filings(number)
    if not filings:
        raise ApiError(f"No accounts filings found for company {number}.")

    best, notes = pick_accounts_before(filings, before) if before else (None, [])
    print(f"Accounts filings for {number} ({len(filings)}):")
    print(f"  {'period end':<11} {'days':>4}  {'filed on':<11} {'type':<22} link")
    for f in filings:
        marker = "  <-- USE THIS ONE" if f is best else ""
        print(f"  {f['period_end'] or '?':<11} {f['period_days'] or '':>4}  {f['filed_on']:<11} "
              f"{f['accounts_type']:<22} {f['link']}{marker}")

    if before:
        print()
        if best:
            print(f"Use the {best['accounts_type']} accounts for the period ended "
                  f"{best['period_end']} (filed {best['filed_on']}): {CHOSEN_BASIS}.")
        for warning in choice_warnings(best, before, notes, unfiled_period_note(number, before)):
            print(f"WARNING: {warning}")


# ---------- Shortlist (batch) mode ----------

def lookup_columns() -> list[str]:
    cols = ["candidate_id", "target_name", "announce_date"]
    for i in range(1, MAX_MATCHES + 1):
        cols += [f"match{i}_number", f"match{i}_name", f"match{i}_status"]
    return cols + ["accounts_for_number", "accounts_for_basis", "period_end", "filed_on",
                   "accounts_type", "chosen_basis", "filed_after_announcement", "link",
                   "warning", "confirmed_number"]


def load_confirmed_numbers() -> dict[str, str]:
    """confirmed_number values typed into an earlier accounts_lookup.csv, by candidate_id."""
    if not LOOKUP_PATH.exists():
        return {}
    with LOOKUP_PATH.open(newline="") as f:
        return {row["candidate_id"]: row.get("confirmed_number", "").strip()
                for row in csv.DictReader(f) if row.get("confirmed_number", "").strip()}


def run_shortlist() -> None:
    with CANDIDATES_PATH.open(newline="") as f:
        shortlist = [row for row in csv.DictReader(f)
                     if row.get("shortlist", "").strip().lower() == "yes"]
    if not shortlist:
        print(f"No rows with shortlist = yes in {CANDIDATES_PATH.name}.")
        return

    confirmed = load_confirmed_numbers()
    rows = []
    for c in shortlist:
        cid, name, before = c["candidate_id"], c["target_name"].strip(), c["announce_date"].strip()
        print(f"{cid}  {name}  (before {before})")
        row = {col: "" for col in lookup_columns()}
        row.update(candidate_id=cid, target_name=name, announce_date=before,
                   confirmed_number=confirmed.get(cid, ""))
        try:
            matches = search_companies(name)
            for i, m in enumerate(matches, 1):
                row.update({f"match{i}_number": m["number"], f"match{i}_name": m["name"],
                            f"match{i}_status": m["status"]})
            if row["confirmed_number"]:
                number, basis = row["confirmed_number"], "confirmed"
            elif matches:
                number, basis = matches[0]["number"], "top match (unconfirmed)"
            else:
                raise ApiError("no search results")
            row.update(accounts_for_number=number, accounts_for_basis=basis)

            best, notes = pick_accounts_before(get_accounts_filings(number), before)
            if best:
                row.update(period_end=best["period_end"], filed_on=best["filed_on"],
                           accounts_type=best["accounts_type"], link=best["link"],
                           chosen_basis=CHOSEN_BASIS,
                           filed_after_announcement="yes" if best["filed_on"] >= before else "no")
            row["warning"] = "; ".join(
                choice_warnings(best, before, notes, unfiled_period_note(number, before)))
        except ApiError as e:
            if e.fatal:
                raise
            row["warning"] = str(e)
        print(f"    -> {row['period_end'] or '-'} {row['accounts_type'] or ''} {row['warning']}")
        rows.append(row)

    LOOKUP_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOOKUP_PATH.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=lookup_columns())
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nWrote {len(rows)} rows to {LOOKUP_PATH}. Check each match "
          "and type the right company number into confirmed_number.")


# ---------- Command line ----------

def iso_date(text: str) -> str:
    try:
        return date.fromisoformat(text).isoformat()
    except ValueError:
        raise argparse.ArgumentTypeError(f"'{text}' is not a YYYY-MM-DD date")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("name", nargs="?", help="company name to search for")
    parser.add_argument("--number", help="Companies House number (skips the search)")
    parser.add_argument("--before", type=iso_date, help="deal announcement date, YYYY-MM-DD")
    parser.add_argument("--shortlist", action="store_true",
                        help="look up every shortlisted row in data/candidates.csv")
    args = parser.parse_args()

    if not args.shortlist and not (args.name or args.number):
        parser.error("give a company name, --number, or --shortlist")

    try:
        if args.shortlist:
            run_shortlist()
        else:
            run_single(args.name, args.number, args.before)
    except ApiError as e:
        print(f"ERROR: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
