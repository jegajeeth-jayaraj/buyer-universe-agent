"""Closed-book contamination check.

For every deal in data/deals.csv, ask the LLM (no web search, no tools)
"who acquired <target>?". If it already names the real buyer, the deal is
contaminated: the agent could be remembering the answer instead of reasoning.

Usage (from the repo root, with the venv active):
    python src/closed_book_check.py --list-models       # see which models your key can use
    python src/closed_book_check.py                      # run the check, write outputs/closed_book_results.csv
    python src/closed_book_check.py --write --cutoff 2025-01-31
        # after checking any 'Check' rows by hand: copy verdicts into deals.csv
        # and set post_cutoff = announce_date after the model's training cutoff

Rules this script follows (from CLAUDE.md):
- The API key is read from .env (GEMINI_API_KEY) and never printed.
- Every response is cached in data/cache/, so re-running costs nothing.
- The LLM only answers the question. Code decides Yes/No by comparing names.
"""

import argparse
import difflib
import json
import os
import re
import sys
import time
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
DEALS = ROOT / "data" / "deals.csv"
CACHE_DIR = ROOT / "data" / "cache" / "closed_book"
OUT = ROOT / "outputs" / "closed_book_results.csv"

# Must be the same model the agent uses in Week 3, or the check means nothing.
DEFAULT_MODEL = "gemini-3.1-flash-lite"
SECONDS_BETWEEN_CALLS = 5  # free tier allows roughly 15 requests a minute

PROMPT = """Answer from your own knowledge only. Do not guess.

Question: was the UK company "{target}" acquired (taken over) by another company or investor?
If yes, who was the acquirer, and in what year was the deal announced?

Reply with JSON only, in exactly this shape:
{{"knows": true or false, "acquirer": "name or null", "year": number or null, "confidence": "low" | "medium" | "high"}}

Set "knows" to false if you do not know or are unsure who the acquirer was."""

# Words that don't help identify a buyer ("Inc.", "Group", "Partners" etc.)
FILLER = {
    "inc", "plc", "ltd", "limited", "llc", "lp", "sa", "ag", "nv", "co", "corp",
    "corporation", "company", "group", "holding", "holdings", "the", "and",
    "partners", "capital", "private", "equity", "investment", "investments",
    "management", "international", "global", "technologies", "fund", "funds",
}
# Short forms the model might use instead of the full name
ALIASES = {"pmi": "philip morris", "hgcapital": "hg", "ea": "electronic arts"}


def core_name(name: str) -> str:
    """'Philip Morris International Inc.' -> 'philip morris'"""
    words = re.sub(r"[^a-z0-9 ]", " ", str(name).lower()).split()
    words = [w for w in words if w not in FILLER]
    text = " ".join(words)
    return ALIASES.get(text, text)


def names_match(model_answer, real_buyer) -> tuple[bool, float]:
    """Return (match?, similarity 0-1). Done in code, not by the LLM."""
    if not model_answer or str(model_answer).lower() in {"null", "none", "unknown", "nan"}:
        return False, 0.0
    a, b = core_name(model_answer), core_name(real_buyer)
    if not a or not b:
        return False, 0.0
    score = difflib.SequenceMatcher(None, a, b).ratio()
    # 'triton' vs 'triton fund v', or 'mars' vs 'mars wrigley'
    contained = (a in b.split() or b in a.split()) or a.startswith(b + " ") or b.startswith(a + " ")
    return (score >= 0.8 or contained), round(score, 2)


def cache_path(model: str, deal_id: str) -> Path:
    return CACHE_DIR / model.replace("/", "_") / f"{deal_id}.json"


def ask_model(client, model: str, deal_id: str, target: str) -> dict:
    """Ask once per deal; afterwards read from the cache."""
    path = cache_path(model, deal_id)
    if path.exists():
        return json.loads(path.read_text())

    from google.genai import types

    prompt = PROMPT.format(target=target)
    for attempt in range(5):
        try:
            resp = client.models.generate_content(
                model=model,
                contents=prompt,
                config=types.GenerateContentConfig(response_mime_type="application/json"),
            )
            break
        except Exception as e:
            code = getattr(e, "code", None)
            # Retry rate limits (429), Google server errors (5xx) and dropped
            # connections (no code at all, e.g. an SSL/network hiccup).
            # A 400/401/403/404 means something is wrong with the request or key, so stop.
            retryable = code is None or code == 429 or (isinstance(code, int) and code >= 500)
            if retryable and attempt < 4:
                wait = 30 * (attempt + 1)
                reason = "rate limited" if code == 429 else f"connection problem ({type(e).__name__})"
                print(f"  {reason}, waiting {wait}s then retrying...")
                time.sleep(wait)
                continue
            raise
    raw = resp.text or ""
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        parsed = {"knows": None, "acquirer": None, "year": None, "confidence": None}

    record = {"deal_id": deal_id, "model": model, "prompt": prompt, "raw": raw, "parsed": parsed,
              "asked_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2))
    time.sleep(SECONDS_BETWEEN_CALLS)
    return record


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.getenv("GEMINI_MODEL", DEFAULT_MODEL))
    ap.add_argument("--list-models", action="store_true", help="list models your key can call, then exit")
    ap.add_argument("--write", action="store_true",
                    help="copy verdicts from outputs/closed_book_results.csv into data/deals.csv (no API calls)")
    ap.add_argument("--cutoff", help="model training cutoff YYYY-MM-DD; with --write also fills post_cutoff")
    args = ap.parse_args()

    if args.write:
        return write_back(args.cutoff)

    load_dotenv(ROOT / ".env")
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        sys.exit("No key found. Add a line GEMINI_API_KEY=... to .env")

    from google import genai
    client = genai.Client(api_key=key)

    if args.list_models:
        for m in client.models.list():
            if "generateContent" in (getattr(m, "supported_actions", None) or []):
                print(m.name.replace("models/", ""))
        return

    deals = pd.read_csv(DEALS, dtype=str)
    rows = []
    print(f"Model: {args.model}\n")
    for _, d in deals.iterrows():
        rec = ask_model(client, args.model, d["deal_id"], d["target_name"])
        p = rec["parsed"] or {}
        said = p.get("acquirer")
        match, score = names_match(said, d["acquirer_name"])
        if match:
            verdict = "Yes"
        elif said and str(said).lower() not in {"null", "none", "unknown"}:
            verdict = "Check"  # named someone else, or a name variant the matcher missed
        else:
            verdict = "No"
        rows.append({
            "deal_id": d["deal_id"], "target_name": d["target_name"],
            "real_acquirer": d["acquirer_name"], "model_acquirer": said,
            "model_year": p.get("year"), "model_confidence": p.get("confidence"),
            "similarity": score, "verdict": verdict,
        })
        print(f"{d['deal_id']}  {verdict:5}  model said: {said!s:35}  real: {d['acquirer_name']}")

    res = pd.DataFrame(rows)
    OUT.parent.mkdir(exist_ok=True)
    res.to_csv(OUT, index=False)

    n = len(res)
    yes, chk = (res.verdict == "Yes").sum(), (res.verdict == "Check").sum()
    print(f"\nKnew the buyer: {yes}/{n} ({yes / n:.0%})   Needs a manual look: {chk}   Saved: {OUT.relative_to(ROOT)}")

    if chk:
        print("Open the 'Check' rows: if the model's name is the same buyer written differently, "
              "change verdict to Yes; if it named a different company, change it to No.")
    print("Next: python src/closed_book_check.py --write --cutoff YYYY-MM-DD")


def write_back(cutoff):
    """Copy the (hand-checked) verdicts from the results file into deals.csv."""
    res = pd.read_csv(OUT, dtype=str)
    if (res.verdict == "Check").any():
        sys.exit("Some rows still say 'Check' in outputs/closed_book_results.csv. Change each to Yes or No first.")
    deals = pd.read_csv(DEALS, dtype=str)
    deals["model_knows_answer"] = deals["deal_id"].map(dict(zip(res.deal_id, res.verdict)))
    if cutoff:
        after = pd.to_datetime(deals["announce_date"]) > pd.Timestamp(cutoff)
        deals["post_cutoff"] = after.map({True: "Yes", False: "No"})
    deals.to_csv(DEALS, index=False)
    print("Updated model_knows_answer" + (" and post_cutoff" if cutoff else "") + " in data/deals.csv")


if __name__ == "__main__":
    main()
