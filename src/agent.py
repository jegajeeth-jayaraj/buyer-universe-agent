"""Agent v1: anonymised target profile in -> 20 candidate buyers out (structured JSON).

The LLM does the judgment (who might buy, and why). It is NOT allowed to produce
financial figures: affordability is checked later by code (financials.py).

Usage (from the repo root, with the venv active; run src/profile.py first):
    python src/agent.py D014 D019 D021          # run on chosen deals
    python src/agent.py D014 --reveal           # also show where the real buyer ranked (for hand checks)
    python src/agent.py --all                   # every deal (Week 5 backtest)

Every response is cached in data/cache/agent/<model>/<prompt version>/, so a
re-run costs nothing. Change PROMPT_VERSION whenever you edit the prompt, so old
answers are not reused for the new prompt.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).resolve().parent))
from closed_book_check import DEFAULT_MODEL, core_name, names_match  # same model as the contamination check  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
PROFILES = ROOT / "outputs" / "profiles.json"
DEALS = ROOT / "data" / "deals.csv"
CACHE_DIR = ROOT / "data" / "cache" / "agent"
OUT_DIR = ROOT / "outputs" / "agent_runs"

PROMPT_VERSION = "v1"
N_BUYERS = 20
SECONDS_BETWEEN_CALLS = 5


# ---------- the shape of the answer we force the model to give ----------

class Buyer(BaseModel):
    name: str            # company or PE firm name
    buyer_type: str      # "Strategic" or "PE"
    country: str         # HQ country
    listed: bool         # is the buyer itself stock-market listed?
    ticker: str | None   # exchange ticker if listed, used later to fetch market data by code
    rationale: str       # 2-3 sentences: strategic fit, overlap, geography
    fit_score: int       # 1 (weak) to 5 (very strong)


class BuyerList(BaseModel):
    buyers: list[Buyer]


SYSTEM = f"""You are an M&A analyst at an investment bank building a buyer universe for a sell-side mandate.

Rules:
- Use ONLY the target profile you are given. Do not try to identify the target company, and do not use any knowledge of what actually happened to it.
- Suggest exactly {N_BUYERS} potential acquirers that existed and were active at the time of the profile's financial year.
- Include both strategic buyers (competitors, adjacent-sector companies, overseas companies wanting to enter the UK) and private equity firms (funds with a relevant platform company, or mid-market generalists that do deals of this size).
- Each buyer must be a real organisation. Use its usual full name. If it is listed, give its main exchange ticker in Yahoo Finance format (e.g. "SAP.DE", "BA.L", "MSFT"); otherwise null.
- Do not state any financial figures for the buyers (no market caps, revenues or deal values). Affordability is checked separately.
- fit_score is your judgment of strategic fit from 1 (weak) to 5 (very strong).
- Order the list from most to least likely buyer."""


def build_prompt(profile: dict) -> str:
    return f"{profile['prompt_text']}\n\nReturn the {N_BUYERS} most likely acquirers as JSON."


# ---------- calling the model, with caching ----------

def cache_path(model: str, deal_id: str) -> Path:
    return CACHE_DIR / model.replace("/", "_") / PROMPT_VERSION / f"{deal_id}.json"


def ask_agent(client, model: str, profile: dict) -> dict:
    path = cache_path(model, profile["deal_id"])
    if path.exists():
        return json.loads(path.read_text())

    from google.genai import types

    prompt = build_prompt(profile)
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM,
        response_mime_type="application/json",
        response_schema=BuyerList,
    )
    for attempt in range(5):
        try:
            resp = client.models.generate_content(model=model, contents=prompt, config=config)
            break
        except Exception as e:
            code = getattr(e, "code", None)
            if (code is None or code == 429 or (isinstance(code, int) and code >= 500)) and attempt < 4:
                wait = 30 * (attempt + 1)
                print(f"  {'rate limited' if code == 429 else 'connection problem'}, retrying in {wait}s...")
                time.sleep(wait)
                continue
            raise

    record = {"deal_id": profile["deal_id"], "model": model, "prompt_version": PROMPT_VERSION,
              "system": SYSTEM, "prompt": prompt, "raw": resp.text,
              "asked_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2, ensure_ascii=False))
    time.sleep(SECONDS_BETWEEN_CALLS)
    return record


# ---------- cleaning and ranking the answer (all in code) ----------

def clean(record: dict, target_name: str) -> tuple[list[dict], bool]:
    """Validate the JSON, tidy fields, drop duplicates, rank by fit score.

    Also drops the target itself if the model lists it as a 'buyer'. That means the
    model recognised the target from the anonymised profile, so it is returned as a
    leak flag and reported, not hidden.
    """
    buyers = BuyerList.model_validate_json(record["raw"]).buyers
    seen, rows, target_named = set(), [], False
    for i, b in enumerate(buyers):
        key = core_name(b.name)
        if not key or key in seen:
            continue  # the model sometimes lists the same buyer twice
        if names_match(b.name, target_name)[0]:
            target_named = True
            continue
        seen.add(key)
        btype = "PE" if b.buyer_type.strip().lower() in {"pe", "private equity", "financial"} else "Strategic"
        rows.append({
            "llm_order": i + 1,
            "name": b.name.strip(),
            "buyer_type": btype,
            "country": b.country.strip(),
            "listed": b.listed,
            "ticker": (b.ticker or "").strip() or None,
            "fit_score": min(5, max(1, int(b.fit_score))),
            "rationale": b.rationale.strip(),
        })
    # Rank: higher fit score first; the model's own order breaks ties.
    rows.sort(key=lambda r: (-r["fit_score"], r["llm_order"]))
    for rank, r in enumerate(rows, start=1):
        r["rank"] = rank
    return rows, target_named


def real_buyer_rank(rows: list[dict], acquirer: str) -> int | None:
    for r in rows:
        if names_match(r["name"], acquirer)[0]:
            return r["rank"]
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("deal_ids", nargs="*", help="e.g. D014 D019 D021")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--reveal", action="store_true", help="show the real buyer's rank (never sent to the model)")
    ap.add_argument("--model", default=os.getenv("GEMINI_MODEL", DEFAULT_MODEL))
    args = ap.parse_args()

    if not PROFILES.exists():
        sys.exit("outputs/profiles.json not found. Run: python src/profile.py")
    profiles = json.loads(PROFILES.read_text())
    ids = list(profiles) if args.all else args.deal_ids
    if not ids:
        sys.exit("Give deal ids (e.g. D014 D019 D021) or --all")
    unknown = [i for i in ids if i not in profiles]
    if unknown:
        sys.exit(f"No profile for: {unknown}")

    load_dotenv(ROOT / ".env")
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        sys.exit("No key found. Add a line GEMINI_API_KEY=... to .env")
    from google import genai
    client = genai.Client(api_key=key)

    truth = pd.read_csv(DEALS, dtype=str).set_index("deal_id")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary = []
    for deal_id in ids:
        rows, target_named = clean(ask_agent(client, args.model, profiles[deal_id]),
                                   truth.loc[deal_id, "target_name"])
        (OUT_DIR / f"{deal_id}.json").write_text(json.dumps(
            {"deal_id": deal_id, "target_named_by_model": target_named, "buyers": rows},
            indent=2, ensure_ascii=False))

        print(f"\n=== {deal_id}: {profiles[deal_id]['sector']} - {profiles[deal_id]['sub_sector']} ===")
        for r in rows[:10]:
            print(f"{r['rank']:>2}. [{r['fit_score']}] {r['name']} ({r['buyer_type']}, {r['country']})")
        n_pe = sum(r["buyer_type"] == "PE" for r in rows)
        print(f"   ... {len(rows)} buyers in total, {n_pe} PE / {len(rows) - n_pe} strategic")
        if target_named:
            print("   LEAK: the model listed the target itself as a buyer, so it recognised it. Removed and flagged.")

        if args.reveal:
            real = truth.loc[deal_id, "acquirer_name"]
            rank = real_buyer_rank(rows, real)
            print(f"   Real buyer: {real} -> {'rank ' + str(rank) if rank else 'NOT LISTED'}")
            summary.append({"deal_id": deal_id, "real_buyer": real, "rank": rank})

    if args.reveal and summary:
        top10 = sum(1 for s in summary if s["rank"] and s["rank"] <= 10)
        print(f"\nReal buyer in top 10: {top10}/{len(summary)} (hand check only, not the backtest)")


if __name__ == "__main__":
    main()
