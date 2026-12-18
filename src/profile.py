"""Build the anonymised target profile that the agent sees for each deal.

The profile is the ONLY information about the target that goes into the LLM
prompt. It is built by code from data/deals.csv plus Companies House, so:
- no names, buyer, deal value or announcement date ever reach the agent;
- every number in it is copied or calculated from the dataset, never by the LLM.

Usage (from the repo root, with the venv active):
    python src/profile.py              # build all profiles -> outputs/profiles.json
    python src/profile.py D014         # print one profile exactly as the agent will see it
    python src/profile.py --no-ch      # skip Companies House (offline)

Companies House adds the target's SIC codes (official industry codes).
The company number is found by searching the target's name. Check the matches
in outputs/profile_ch_matches.csv; to fix a wrong one, add the right number to
data/company_numbers.csv (columns: deal_id,company_number).
"""

import argparse
import json
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from find_accounts import ApiError, get_json, search_companies  # noqa: E402  (reuses the cached API client)

ROOT = Path(__file__).resolve().parent.parent
DEALS = ROOT / "data" / "deals.csv"
NUMBER_OVERRIDES = ROOT / "data" / "company_numbers.csv"
OUT_JSON = ROOT / "outputs" / "profiles.json"
OUT_MATCHES = ROOT / "outputs" / "profile_ch_matches.csv"

# Words ignored when comparing a deal's target_name with Companies House names
SUFFIXES = {"plc", "limited", "ltd", "group", "holdings", "holding", "the"}


def core(name: str) -> str:
    words = re.sub(r"[^a-z0-9 ]", " ", str(name).lower()).split()
    return " ".join(w for w in words if w not in SUFFIXES)


def financial_year(notes: str) -> str | None:
    """Pull 'FY to 31 Dec 2017' (or '52 weeks to 2 Jul 2023') out of the notes -> 'Dec 2017'."""
    m = re.search(r"(?:FY|weeks) to \d{1,2} (\w{3})\w* (\d{4})", str(notes))
    return f"{m.group(1)} {m.group(2)}" if m else None


def find_company_number(deal_id: str, target_name: str, overrides: dict) -> tuple[str | None, str]:
    """Return (company number, name it matched on Companies House)."""
    if deal_id in overrides:
        return overrides[deal_id], "(set by hand in data/company_numbers.csv)"
    # After a takeover most plcs are renamed '... Limited', so compare core names.
    for m in search_companies(target_name):
        if core(m["name"]).startswith(core(target_name)):
            return m["number"], m["name"]
    return None, "(no confident match - add it to data/company_numbers.csv)"


# Listed groups often register the parent as a holding company. These codes say
# nothing about what the business does, so they are dropped from the profile.
HOLDCO_SIC = {"70100", "64201", "64202", "64203", "64204", "64205", "64209", "82990", "74990"}


def sic_codes(number: str) -> list[str]:
    data = get_json(f"/company/{number}", {})
    return [c for c in (data.get("sic_codes") or []) if c not in HOLDCO_SIC]


def build_profile(row: pd.Series, sic: list[str] | None) -> dict:
    rev, ebitda = float(row.target_revenue_gbp_m), float(row.target_ebitda_gbp_m)
    # The description ends with a rounded size sentence; the exact figures are given below instead.
    business = re.sub(r"\s*Annual revenue is about .*$", "", row.target_anon_description).strip()
    return {
        "deal_id": row.deal_id,
        "sector": row.sector,
        "sub_sector": row.sub_sector,
        "business": business,
        "listing": "UK-listed plc",
        "financial_year": financial_year(row.notes),
        "revenue_gbp_m": round(rev, 1),
        "ebitda_gbp_m": round(ebitda, 1),
        "ebitda_margin_pct": round(100 * ebitda / rev, 1),  # calculated here, not by the LLM
        "sic_codes": sic or [],
    }


def to_prompt_text(p: dict) -> str:
    """The exact block of text pasted into the agent's prompt."""
    lines = [
        "TARGET COMPANY (anonymised)",
        f"Sector: {p['sector']} - {p['sub_sector']}",
        f"Listing: {p['listing']}",
        f"Business: {p['business']}",
        f"Latest financial year before the sale (year to {p['financial_year'] or 'n/a'}):",
        f"  Revenue: £{p['revenue_gbp_m']:,.1f}m",
        f"  EBITDA: £{p['ebitda_gbp_m']:,.1f}m (margin {p['ebitda_margin_pct']}%)",
    ]
    if p["sic_codes"]:
        lines.append(f"UK SIC codes: {', '.join(p['sic_codes'])}")
    return "\n".join(lines)


def leak_check(row: pd.Series, text: str) -> list[str]:
    """Distinctive words from the target or buyer name must not appear in the profile."""
    generic = {"plc", "group", "holdings", "inc", "ltd", "the", "international", "partners", "capital",
               "private", "equity", "investment", "global", "technologies", "communications", "energy",
               "homes", "reit", "warehouse", "learning", "alpha", "hotel", "good", "ip", "dairy", "logistics"}
    words = set(re.findall(r"[a-z]+", f"{row.target_name} {row.acquirer_name}".lower())) - generic
    return [w for w in words if re.search(rf"\b{w}\b", text.lower())]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("deal_id", nargs="?", help="print one profile, e.g. D014")
    ap.add_argument("--no-ch", action="store_true", help="skip Companies House SIC codes")
    args = ap.parse_args()

    deals = pd.read_csv(DEALS, dtype=str)
    if args.deal_id:
        deals = deals[deals.deal_id == args.deal_id]
        if deals.empty:
            sys.exit(f"No deal {args.deal_id} in deals.csv")

    overrides = {}
    if NUMBER_OVERRIDES.exists():
        o = pd.read_csv(NUMBER_OVERRIDES, dtype=str)
        overrides = dict(zip(o.deal_id, o.company_number))

    profiles, matches, leaks = {}, [], []
    for _, row in deals.iterrows():
        sic, number, ch_name = None, None, "(skipped)"
        if not args.no_ch:
            try:
                number, ch_name = find_company_number(row.deal_id, row.target_name, overrides)
                sic = sic_codes(number) if number else None
            except ApiError as e:
                if e.fatal:
                    sys.exit(str(e))
                ch_name = f"(error: {e})"
        p = build_profile(row, sic)
        text = to_prompt_text(p)
        p["prompt_text"] = text
        profiles[row.deal_id] = p
        matches.append({"deal_id": row.deal_id, "target_name": row.target_name,
                        "company_number": number, "companies_house_name": ch_name,
                        "sic_codes": " ".join(p["sic_codes"]) or "(only holding-company codes)" if number else ""})
        if bad := leak_check(row, text):
            leaks.append(f"{row.deal_id}: {bad}")

    if args.deal_id:
        print(profiles[args.deal_id]["prompt_text"])
    else:
        OUT_JSON.parent.mkdir(exist_ok=True)
        OUT_JSON.write_text(json.dumps(profiles, indent=2, ensure_ascii=False))
        pd.DataFrame(matches).to_csv(OUT_MATCHES, index=False)
        missing = sum(1 for m in matches if not m["sic_codes"])
        print(f"Built {len(profiles)} profiles -> {OUT_JSON.relative_to(ROOT)}")
        print(f"Companies House matches -> {OUT_MATCHES.relative_to(ROOT)} "
              f"(check the names; {missing} without SIC codes)")

    if leaks:
        print("\nWARNING - possible name leaks, fix the description before using:")
        print("\n".join(leaks))
    elif not args.deal_id:
        print("Leak check passed: no target or buyer names in any profile.")


if __name__ == "__main__":
    main()
