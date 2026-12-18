"""Buyer financials and the ability-to-pay check. All numbers come from code and yfinance.

For a listed buyer, as at the day before the deal was announced:
    market cap  = share price x shares outstanding
    net debt    = total debt - lease liabilities - cash   (latest annual balance sheet before that date)
                  Leases are excluded because Yahoo's EBITDA for US-GAAP companies still deducts
                  operating lease costs; counting the leases as debt as well would double-penalise.
    EBITDA      = latest annual EBITDA before that date
All converted to GBP at that day's exchange rate.

Ability to pay (rules, documented so they can be explained and changed):
    debt headroom = MAX_LEVERAGE x (buyer EBITDA + target EBITDA) - buyer net debt
      "Yes"      deal fits inside debt headroom (could be funded with debt alone)
      "Stretch"  deal fits inside debt headroom + EQUITY_SHARE of market cap (would need new shares too)
      "No"       deal is bigger than both
    If the buyer's EBITDA is missing or negative, a market-cap rule is used instead:
      Yes if deal <= 10% of market cap, Stretch if <= 50%, else No.
    PE firms and unlisted companies have no public numbers -> "Not assessed" (never filtered out).

yfinance is an unofficial Yahoo Finance library: cross-check any figure you quote.
"""

import json
import math
import warnings
from datetime import date, timedelta
from pathlib import Path

# yfinance triggers harmless pandas 3 deprecation warnings ("inplace keyword") on every call.
warnings.filterwarnings("ignore", message=".*inplace keyword.*")

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / "data" / "cache" / "yfinance"

MAX_LEVERAGE = 3.5      # net debt / EBITDA a lender would typically accept after a deal
EQUITY_SHARE = 0.25     # share of its market cap a buyer could plausibly raise in new equity


def _num(x):
    """yfinance values -> float, or None if missing/NaN."""
    try:
        x = float(x)
        return None if math.isnan(x) else x
    except (TypeError, ValueError):
        return None


def _latest_before(df, rows, asof: date):
    """Value of the first matching row in the latest column dated on/before asof."""
    if df is None or getattr(df, "empty", True):
        return None, None
    cols = sorted([c for c in df.columns if c.date() <= asof], reverse=True)
    for col in cols:
        for row in rows:
            if row in df.index:
                v = _num(df.loc[row, col])
                if v is not None:
                    return v, col.date().isoformat()
    return None, None


def _fx_to_gbp(yf, currency: str, asof: date) -> float | None:
    """How many GBP one unit of `currency` was worth on asof."""
    if currency == "GBP":
        return 1.0
    hist = yf.Ticker(f"GBP{currency}=X").history(start=asof - timedelta(days=10), end=asof + timedelta(days=1))
    if hist.empty:
        return None
    return 1.0 / float(hist["Close"].iloc[-1])


def fetch_raw(ticker: str, asof: date) -> dict:
    """Pull and cache the buyer's figures in their own currencies (no judgement here)."""
    path = CACHE_DIR / f"{ticker.replace('/', '_')}_{asof.isoformat()}.json"
    if path.exists():
        cached = json.loads(path.read_text())
        if not cached.get("found") or "lease_debt" in cached:
            return cached
        # older cache entry without lease data -> fetch again

    import yfinance as yf

    t = yf.Ticker(ticker)
    out = {"ticker": ticker, "asof": asof.isoformat(), "found": False}
    hist = t.history(start=asof - timedelta(days=10), end=asof + timedelta(days=1), auto_adjust=False)
    if not hist.empty:
        out["found"] = True
        price, cur = float(hist["Close"].iloc[-1]), t.history_metadata.get("currency")
        if cur == "GBp":            # London prices are quoted in pence
            price, cur = price / 100, "GBP"
        out["price"], out["price_currency"] = price, cur

        shares = None
        try:
            s = t.get_shares_full(start=asof - timedelta(days=400), end=asof + timedelta(days=1))
            if s is not None and len(s):
                shares = float(s.iloc[-1])
        except Exception:
            pass
        info = {}
        try:
            info = t.info or {}
        except Exception:
            pass
        if shares is None and info.get("sharesOutstanding"):
            shares = float(info["sharesOutstanding"])
            out["shares_note"] = "current share count (historical not available)"
        out["shares"] = shares
        out["fin_currency"] = info.get("financialCurrency") or cur

        out["total_debt"], out["bs_date"] = _latest_before(t.balance_sheet, ["Total Debt"], asof)
        out["lease_debt"], _ = _latest_before(t.balance_sheet, ["Capital Lease Obligations"], asof)
        out["cash"], _ = _latest_before(
            t.balance_sheet, ["Cash Cash Equivalents And Short Term Investments", "Cash And Cash Equivalents"], asof)
        out["ebitda"], out["is_date"] = _latest_before(t.income_stmt, ["EBITDA", "Normalized EBITDA"], asof)

        out["fx_price"] = _fx_to_gbp(yf, cur, asof) if cur else None
        out["fx_fin"] = _fx_to_gbp(yf, out["fin_currency"], asof) if out["fin_currency"] else None

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2))
    return out


def to_gbp(raw: dict) -> dict:
    """Market cap, net debt and EBITDA in £m, or None where data is missing."""
    def m(x, fx):
        return round(x * fx / 1e6, 1) if x is not None and fx else None

    mcap = None
    if raw.get("price") is not None and raw.get("shares") and raw.get("fx_price"):
        mcap = round(raw["price"] * raw["shares"] * raw["fx_price"] / 1e6, 1)
    net_debt = None
    if raw.get("total_debt") is not None or raw.get("cash") is not None:
        debt = (raw.get("total_debt") or 0) - (raw.get("lease_debt") or 0)
        net_debt = m(debt - (raw.get("cash") or 0), raw.get("fx_fin"))
    return {"market_cap_gbp_m": mcap, "net_debt_gbp_m": net_debt,
            "ebitda_gbp_m": m(raw.get("ebitda"), raw.get("fx_fin"))}


def ability_to_pay(fin: dict, deal_ev: float, target_ebitda: float) -> tuple[str, str]:
    """Return (status, one-line reason). deal_ev and target_ebitda in £m."""
    mcap, nd, eb = fin["market_cap_gbp_m"], fin["net_debt_gbp_m"], fin["ebitda_gbp_m"]
    if mcap is None:
        return "No data", "market cap not available"
    if eb is not None and eb > 0 and nd is not None:
        headroom = MAX_LEVERAGE * (eb + target_ebitda) - nd
        lev = nd / eb
        reason = (f"net debt/EBITDA {lev:.1f}x; debt headroom £{headroom:,.0f}m vs deal £{deal_ev:,.0f}m; "
                  f"market cap £{mcap:,.0f}m")
        if deal_ev <= headroom:
            return "Yes", reason
        if deal_ev <= max(headroom, 0) + EQUITY_SHARE * mcap:
            return "Stretch", reason
        return "No", reason
    share = deal_ev / mcap
    reason = f"EBITDA/net debt unavailable; deal is {share:.0%} of market cap £{mcap:,.0f}m"
    if share <= 0.10:
        return "Yes", reason
    if share <= 0.50:
        return "Stretch", reason
    return "No", reason
