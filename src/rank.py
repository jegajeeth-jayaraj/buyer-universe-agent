"""Re-rank the agent's buyers after the ability-to-pay check.

Steps for each deal (run src/agent.py first):
1. Estimate the deal size WITHOUT using the real deal value (that is the hidden answer):
       estimated EV = target EBITDA x ASSUMED_MULTIPLE
2. For each listed buyer, get market cap, net debt and EBITDA as at the day before the
   announcement (financials.py) and apply the ability-to-pay rules.
3. Filter: buyers marked "No" drop to the bottom (kept in the file, marked excluded).
   Everyone else keeps the agent's order (fit score, then the model's own order).
   PE firms and private companies are "Not assessed" and are never penalised for it.

Usage:
    python src/rank.py D014 D019 D021 --reveal
    python src/rank.py --all
"""

import argparse
import json
import sys
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from closed_book_check import names_match  # noqa: E402
from financials import ability_to_pay, fetch_raw, to_gbp  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "outputs" / "agent_runs"
DEALS = ROOT / "data" / "deals.csv"
OUT_DIR = ROOT / "outputs" / "ranked"

# Placeholder mid-market EV/EBITDA multiple for sizing the deal. Week 4's precedent
# deals table should replace this with a sector-specific range.
ASSUMED_MULTIPLE = 12


def rank_deal(deal: pd.Series, run: dict) -> pd.DataFrame:
    asof = date.fromisoformat(deal.announce_date) - timedelta(days=1)
    target_ebitda = float(deal.target_ebitda_gbp_m)
    est_ev = round(target_ebitda * ASSUMED_MULTIPLE, 1)

    rows = []
    for b in run["buyers"]:
        row = {"llm_rank": b["rank"], "name": b["name"], "buyer_type": b["buyer_type"],
               "country": b["country"], "fit_score": b["fit_score"], "ticker": b["ticker"],
               "market_cap_gbp_m": None, "net_debt_gbp_m": None, "ebitda_gbp_m": None}
        if b["buyer_type"] == "PE" or not b["listed"] or not b["ticker"]:
            row["ability"], row["reason"] = "Not assessed", "PE or private: no public financials"
        else:
            try:
                raw = fetch_raw(b["ticker"], asof)
            except Exception as e:
                raw = {"found": False, "error": str(e)[:100]}
            if not raw.get("found"):
                row["ability"] = "No data"
                row["reason"] = f"ticker {b['ticker']} not found on Yahoo Finance - check the buyer exists"
            else:
                fin = to_gbp(raw)
                row.update(fin)
                row["ability"], row["reason"] = ability_to_pay(fin, est_ev, target_ebitda)
                if raw.get("shares_note"):
                    row["reason"] += f" ({raw['shares_note']})"
        rows.append(row)

    df = pd.DataFrame(rows)
    df["excluded"] = df["ability"] == "No"
    df = df.sort_values(["excluded", "llm_rank"]).reset_index(drop=True)
    df.insert(0, "final_rank", [i + 1 if not ex else None for i, ex in enumerate(df["excluded"])])
    df.attrs.update(est_ev=est_ev, asof=asof.isoformat())
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("deal_ids", nargs="*")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--reveal", action="store_true", help="show the real buyer's rank")
    args = ap.parse_args()

    deals = pd.read_csv(DEALS, dtype=str).set_index("deal_id", drop=False)
    ids = sorted(p.stem for p in RUNS.glob("D*.json")) if args.all else args.deal_ids
    if not ids:
        sys.exit("Give deal ids (e.g. D014 D019 D021) or --all")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    hits = []
    for deal_id in ids:
        path = RUNS / f"{deal_id}.json"
        if not path.exists():
            sys.exit(f"No agent run for {deal_id}. Run: python src/agent.py {deal_id}")
        run = json.loads(path.read_text())
        df = rank_deal(deals.loc[deal_id], run)
        df.to_csv(OUT_DIR / f"{deal_id}.csv", index=False)

        print(f"\n=== {deal_id}  (estimated EV £{df.attrs['est_ev']:,.0f}m = target EBITDA x "
              f"{ASSUMED_MULTIPLE}; market data as at {df.attrs['asof']}) ===")
        for _, r in df.head(10).iterrows():
            pos = "--" if r.excluded else f"{int(r.final_rank):>2}"
            print(f"{pos}. {r['name']} ({r.buyer_type}) - {r.ability}")
        counts = df["ability"].value_counts().to_dict()
        print("   ability to pay: " + ", ".join(f"{k} {v}" for k, v in counts.items()))
        if run.get("target_named_by_model"):
            print("   LEAK flag from agent: model named the target itself")

        if args.reveal:
            real = deals.loc[deal_id, "acquirer_name"]
            match = df[[names_match(n, real)[0] for n in df["name"]]]
            if match.empty:
                print(f"   Real buyer: {real} -> NOT LISTED")
                hits.append(None)
            else:
                r = match.iloc[0]
                where = "EXCLUDED by ability-to-pay" if r.excluded else f"rank {int(r.final_rank)}"
                print(f"   Real buyer: {real} -> {where} (agent rank {r.llm_rank})")
                hits.append(None if r.excluded else int(r.final_rank))

    if args.reveal and hits:
        top10 = sum(1 for h in hits if h and h <= 10)
        print(f"\nReal buyer in final top 10: {top10}/{len(hits)}")


if __name__ == "__main__":
    main()
