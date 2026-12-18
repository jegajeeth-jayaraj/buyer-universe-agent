"""Week 5 backtest: run every deal, score the agent against the real buyers, compare with a baseline.

    python src/backtest.py                 # full run (first time ~10-20 min, mostly Yahoo lookups; then cached)
    python src/backtest.py --skip-baseline # agent only
    python src/backtest.py --v2            # agent v2 (adds a PE-only call); saves *_v2 files

What it measures (the real buyer is only used here, never sent to the model):
- top-1 / top-5 / top-10 hit rate: share of deals where the real buyer is ranked that high
  after the ability-to-pay filter; also "in list" (anywhere in the 20).
- Reported separately for CLEAN deals (model failed the closed-book check, so it can't
  just be remembering) and CONTAMINATED deals (model knew the buyer). The clean figure
  is the honest headline.
- Split by the real buyer's type (Strategic vs PE).

Baseline ("the largest companies in the same sector"):
  the model is given ONLY the sector and sub-sector labels (no profile) and asked to list
  large listed companies in that space; code then ranks them by market cap at the deal
  date and keeps the top 10. If the agent can't beat this, it isn't adding much.

Every miss gets an automatic first-guess reason (PE / cross-border / UK strategic,
or removed by the affordability filter). Add your own judgement in the
miss_reason_manual column, e.g. "opportunistic deal" or "buyer too small/private".

Outputs: outputs/backtest_results.csv (one row per deal) and outputs/backtest_summary.md
"""

import argparse
import json
import os
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).resolve().parent))
import agent  # noqa: E402
from closed_book_check import DEFAULT_MODEL, names_match  # noqa: E402
from financials import fetch_raw, to_gbp  # noqa: E402
from rank import rank_deal  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DEALS = ROOT / "data" / "deals.csv"
PROFILES = ROOT / "outputs" / "profiles.json"
BASELINE_CACHE = ROOT / "data" / "cache" / "baseline"
OUT_CSV = ROOT / "outputs" / "backtest_results.csv"
OUT_MD = ROOT / "outputs" / "backtest_summary.md"


# ---------- baseline ----------

class Company(BaseModel):
    name: str
    ticker: str


class CompanyList(BaseModel):
    companies: list[Company]


def baseline_list(client, model: str, deal: pd.Series, year: str) -> list[dict]:
    """Ask for large listed companies in the sector (labels only), then rank by market cap in code."""
    path = BASELINE_CACHE / model.replace("/", "_") / f"{deal.deal_id}.json"
    if path.exists():
        rec = json.loads(path.read_text())
    else:
        from google.genai import types
        prompt = (f"List 15 of the largest stock-market-listed companies in the world that operate in "
                  f"'{deal.sector} - {deal.sub_sector}' as of {year}. Give each company's name and its "
                  f"main ticker in Yahoo Finance format (e.g. 'BA.L', 'SAP.DE', 'MSFT').")
        config = types.GenerateContentConfig(response_mime_type="application/json", response_schema=CompanyList)
        for attempt in range(5):
            try:
                resp = client.models.generate_content(model=model, contents=prompt, config=config)
                break
            except Exception as e:
                code = getattr(e, "code", None)
                if (code is None or code == 429 or (isinstance(code, int) and code >= 500)) and attempt < 4:
                    time.sleep(30 * (attempt + 1))
                    continue
                raise
        rec = {"deal_id": deal.deal_id, "prompt": prompt, "raw": resp.text}
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(rec, indent=2, ensure_ascii=False))
        time.sleep(agent.SECONDS_BETWEEN_CALLS)

    asof = date.fromisoformat(deal.announce_date) - timedelta(days=1)
    rows = []
    for c in CompanyList.model_validate_json(rec["raw"]).companies:
        try:
            mcap = to_gbp(fetch_raw(c.ticker, asof))["market_cap_gbp_m"]
        except Exception:
            mcap = None
        if mcap:
            rows.append({"name": c.name, "ticker": c.ticker, "market_cap_gbp_m": mcap})
    rows.sort(key=lambda r: -r["market_cap_gbp_m"])
    return rows[:10]


# ---------- scoring ----------

def miss_reason(deal: pd.Series, excluded: bool) -> str:
    if excluded:
        return "in list but removed by affordability filter"
    pe = deal.acquirer_type == "PE"
    foreign = deal.acquirer_country != "UK"
    if pe and foreign:
        return "cross-border PE buyer missed"
    if pe:
        return "UK PE buyer missed"
    if foreign:
        return "cross-border strategic buyer missed"
    return "UK strategic buyer missed"


def md(df: pd.DataFrame) -> str:
    """DataFrame -> markdown table (avoids needing the tabulate package)."""
    cols = [str(c) for c in df.columns]
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    out += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(out)


def rate(series: pd.Series, k: int) -> str:
    n = len(series)
    if n == 0:
        return "-"
    hits = int(((series.notna()) & (series <= k)).sum())
    return f"{hits}/{n} ({hits / n:.0%})"


def summary_table(df: pd.DataFrame, rank_col: str) -> pd.DataFrame:
    groups = {
        "Clean (model didn't know buyer)": df[df.model_knows_answer == "No"],
        "Contaminated (model knew buyer)": df[df.model_knows_answer == "Yes"],
        "All deals": df,
        "Clean, strategic buyer": df[(df.model_knows_answer == "No") & (df.acquirer_type == "Strategic")],
        "Clean, PE buyer": df[(df.model_knows_answer == "No") & (df.acquirer_type == "PE")],
    }
    rows = []
    for name, g in groups.items():
        rows.append({"Group": name, "Deals": len(g),
                     "Top 1": rate(g[rank_col], 1), "Top 5": rate(g[rank_col], 5),
                     "Top 10": rate(g[rank_col], 10), "In final list": rate(g[rank_col], 99)})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-baseline", action="store_true")
    ap.add_argument("--model", default=os.getenv("GEMINI_MODEL", DEFAULT_MODEL))
    ap.add_argument("--v2", action="store_true", help="use agent v2 (dedicated PE-buyer call)")
    args = ap.parse_args()
    suffix = "_v2" if args.v2 else ""
    out_csv = OUT_CSV.with_name(f"backtest_results{suffix}.csv")
    out_md = OUT_MD.with_name(f"backtest_summary{suffix}.md")
    runs_dir = agent.OUT_DIR.parent / ("agent_runs_v2" if args.v2 else "agent_runs")

    if not PROFILES.exists():
        sys.exit("outputs/profiles.json not found. Run: python src/profile.py")
    profiles = json.loads(PROFILES.read_text())
    deals = pd.read_csv(DEALS, dtype=str)
    if deals.model_knows_answer.isna().any():
        sys.exit("Fill model_knows_answer first: python src/closed_book_check.py, then --write")

    load_dotenv(ROOT / ".env")
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        sys.exit("No key found. Add a line GEMINI_API_KEY=... to .env")
    from google import genai
    client = genai.Client(api_key=key)

    runs_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for _, d in deals.iterrows():
        print(f"{d.deal_id} {d.target_name[:30]:30} ", end="", flush=True)
        buyers, target_named = agent.run_deal(client, args.model, profiles[d.deal_id], d.target_name, args.v2)
        run = {"deal_id": d.deal_id, "target_named_by_model": target_named, "buyers": buyers}
        (runs_dir / f"{d.deal_id}.json").write_text(json.dumps(run, indent=2, ensure_ascii=False))
        ranked = rank_deal(d, run)

        match = ranked[[names_match(n, d.acquirer_name)[0] for n in ranked["name"]]]
        llm_rank = final_rank = None
        excluded = False
        if not match.empty:
            m = match.iloc[0]
            llm_rank = int(m.llm_rank)
            excluded = bool(m.excluded)
            final_rank = None if excluded else int(m.final_rank)

        base_rank = None
        if not args.skip_baseline:
            year = (profiles[d.deal_id].get("financial_year") or d.announce_date[:4])[-4:]
            for i, b in enumerate(baseline_list(client, args.model, d, year), start=1):
                if names_match(b["name"], d.acquirer_name)[0]:
                    base_rank = i
                    break

        hit = final_rank is not None and final_rank <= 10
        results.append({
            "deal_id": d.deal_id, "target_name": d.target_name, "acquirer_name": d.acquirer_name,
            "acquirer_type": d.acquirer_type, "acquirer_country": d.acquirer_country,
            "model_knows_answer": d.model_knows_answer, "post_cutoff": d.post_cutoff,
            "target_named_by_model": target_named,
            "agent_rank_before_filter": llm_rank, "final_rank": final_rank, "baseline_rank": base_rank,
            "n_pe_suggested": int((ranked.buyer_type == "PE").sum()),
            "miss_reason_auto": "" if hit else miss_reason(d, excluded),
            "miss_reason_manual": "",
        })
        print(f"final rank: {final_rank or '-':>3}   baseline: {base_rank or '-'}")

    df = pd.DataFrame(results)
    df.to_csv(out_csv, index=False)

    agent_tbl = summary_table(df, "final_rank")
    lines = ["# Backtest results", "",
             f"Model: `{args.model}`, agent {'v2 (v1 + PE-only call, interleaved)' if args.v2 else 'v1'}. {len(df)} deals; "
             f"{(df.model_knows_answer == 'No').sum()} clean, {(df.model_knows_answer == 'Yes').sum()} contaminated.",
             "", "## Agent (after affordability filter)", "", md(agent_tbl)]
    if not args.skip_baseline:
        lines += ["", "## Baseline: 10 largest listed companies in the sector", "",
                  md(summary_table(df, "baseline_rank"))]
    misses = df[df.miss_reason_auto != ""]
    lines += ["", "## Why the clean misses happened (automatic first guess)", "",
              misses[misses.model_knows_answer == "No"].miss_reason_auto.value_counts()
              .rename_axis("Reason").reset_index(name="Deals").pipe(md),
              "", f"Deals where the model named the target itself (anonymisation leak): "
                  f"{int(df.target_named_by_model.sum())}",
              "", "Small sample: treat every percentage as indicative only."]
    out_md.write_text("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))
    print(f"\nSaved {out_csv.relative_to(ROOT)} and {out_md.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
