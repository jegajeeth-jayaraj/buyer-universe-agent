# buyer-universe-agent

An LLM agent that reads an anonymised profile of a UK company and proposes a ranked list of likely acquirers, the "buyer universe" an M&A team builds at the start of a sell-side mandate. It was backtested on 25 completed takeovers of UK-listed companies with the real buyer hidden.

The main finding is about evaluation. On deals the model could not have memorised, the agent put the real buyer in its top 10 on 2 of 12 deals, the same as a simple sector baseline. On deals the model already knew about, the hit rate was 7 of 13. A contamination check is therefore essential before trusting any LLM backtest of this kind.

## How it works

```
deals.csv ──> profile.py ──> agent.py ──> financials.py + rank.py ──> backtest.py
 (25 deals)   anonymised      LLM: 20      market cap, net debt,       hit rates vs
              profile         buyers as    ability-to-pay filter       real buyer and
                              JSON                                      baseline
```

1. **Dataset** (`data/deals.csv`). 25 completed takeovers of UK-listed targets announced between April 2018 and October 2025, across 14 sectors with no more than 4 deals in any one. The buyers split 13 strategic and 12 private equity. Target revenue and EBITDA come from the last results published before each announcement, with the calculation written out in the `notes` column.
2. **Profile** (`src/profile.py`). Each target becomes a short anonymised description plus revenue, EBITDA and margin computed in code, with Companies House SIC codes where they describe the business. No name, buyer, deal value or announcement date reaches the model. A leak check confirms no distinctive word from the target or buyer name appears in the text.
3. **Agent** (`src/agent.py`). Gemini (`gemini-3.1-flash-lite`) returns 20 buyers in a fixed JSON schema with name, type, country, ticker, a 1–5 fit score and a rationale. The prompt tells it to use only the profile and forbids financial figures. Code validates the JSON, removes duplicates and ranks by fit score. If the model lists the target itself as a buyer, code removes it and flags the deal.
4. **Ability to pay** (`src/financials.py`, `src/rank.py`). For each listed buyer, code pulls market cap, net debt (excluding leases) and EBITDA from Yahoo Finance as at the day before the announcement, converted to GBP. The deal is sized at target EBITDA × 12, never the real price. A buyer passes if the deal fits within debt headroom at 3.5x leverage, or within that plus new equity worth 25% of its market cap. Buyers that fail drop to the bottom. PE firms have no public balance sheet, so they are never filtered.
5. **Backtest** (`src/backtest.py`). Records where the real buyer ranks and compares the agent with a baseline of the 10 largest listed companies in the sector, ranked by market cap in code.

Every API response is cached in `data/cache/`, so every result here can be reproduced without new API calls.

## Controlling for memorisation

An LLM may simply remember who bought a company. Two checks deal with this.

- **Closed-book check** (`src/closed_book_check.py`). The model was asked directly "who acquired X?" for every deal, with code deciding whether its answer matched. It named the correct buyer for all 13 deals announced up to March 2024 and for none of the 12 announced from November 2024. That split fits the model's January 2025 training cutoff. The 12 deals it could not answer are the **clean** set and give the headline figures.
- **Target recognition flag**. If the agent lists the target itself among the buyers, it has recognised the company from the anonymised profile. This happened on 14 of 25 deals.

## Results (agent v1)

Real buyer's rank after the ability-to-pay filter. Counts are shown because the samples are small.

| Group | Deals | Top 1 | Top 5 | Top 10 |
|---|---|---|---|---|
| **Clean (model didn't know buyer)** | 12 | 1/12 | 2/12 | **2/12 (17%)** |
| Contaminated (model knew buyer) | 13 | 2/13 | 6/13 | 7/13 (54%) |
| All deals | 25 | 3/25 | 8/25 | 9/25 (36%) |
| Clean, strategic buyer | 5 | 1/5 | 1/5 | 1/5 |
| Clean, PE buyer | 7 | 0/7 | 1/7 | 1/7 |

**Baseline**: the 10 largest listed companies in the sector, ranked by market cap.

| Group | Top 10 |
|---|---|
| Clean | 2/12 (17%) |
| Contaminated | 3/13 (23%) |
| Clean, strategic buyer | 2/5 |
| Clean, PE buyer | 0/7 |

### Reading the results

- **On clean deals the agent ties the baseline.** It ranks its hits higher (one at number 1) and catches one PE buyer where the baseline catches none. The baseline does better on strategic buyers.
- **Memory inflates performance.** The hit rate on contaminated deals is more than three times the clean rate. Reporting all 25 deals together (36%) would have overstated the agent.
- **Both clean hits came from deals where the model had recognised the target.** On the 6 clean deals where anonymisation held, the agent scored 0. Knowing a company that existed before the cutoff is not the same as knowing its later buyer, but it is information beyond the profile.

### Why the clean deals were missed

| Deal | Real buyer | What happened |
|---|---|---|
| Café-bar chain | Fortress Investment Group (US) | Opportunistic US investor, not a sector specialist. The agent listed UK pub groups and sector PE funds |
| Learning software | General Atlantic (US) | Growth investor. The agent listed buyout funds |
| Renewable energy supplier | Esyasoft (UAE) | Little-known overseas strategic buyer |
| Social housing services | Sureserve (UK, private) | Private competitor with little public profile |
| Warehouse REIT | Blackstone (US) | **Hit, rank 4** |
| Chip connectivity IP | Qualcomm (US) | Near miss. The agent named its peers (Arm, Broadcom, Marvell, NVIDIA) but not Qualcomm. The baseline ranked it 7th |
| Engineering consultancy | WSP Global (Canada) | **Hit, rank 1** |
| Industrial chain maker | MPE Partners (US) | Small US mid-market fund |
| Energy consultancy | HGGC (US) | US mid-market fund |
| B2B FX payments | Corpay (US) | Plausible strategic buyer the agent missed |
| Claimant services | Harwood Private Equity (UK) | Small UK fund |
| Public-sector software | Long Path Partners (US) | Long-term public-equity investor that already held a stake, not a classic buyout fund |

Six of the ten misses were PE buyers, five of them from outside the UK.

## The improvement attempt (agent v2)

v1 ranked PE firms low because a "strategic fit" score favours trade buyers. v2 added a second call asking only for PE firms and interleaved the two lists so each buyer type gets equal weight.

| | Clean top 10 | Clean PE buyers | Contaminated top 10 |
|---|---|---|---|
| v1 | 2/12 | 1/7 | 7/13 |
| v2 | 2/12 | 1/7 | 6/13 |

v2 did not help. The PE call named the same well-known funds for almost every deal (Bridgepoint, Hg, Permira, Inflexion) while the real buyers came from a long tail of smaller US funds, growth investors and credit investors. Prompting harder does not give the model knowledge it lacks. The fix is data, for example a database of which funds own companies in each sector. v2 was also designed after seeing v1's misses on the same deals, so even a gain would have needed testing on fresh deals.

## Problems found and fixed during the build

- The affordability filter first excluded GXO, the real buyer of Wincanton, because Yahoo's "Total Debt" includes lease liabilities while its EBITDA does not add lease costs back. Net debt now excludes leases. This changed one contaminated deal and no clean ones.
- The agent suggested The Restaurant Group plc as a buyer for a November 2024 deal, but Yahoo reports that ticker as delisted by then. The ticker lookup is also how the pipeline catches buyers or tickers the model has invented.
- Four Companies House name searches matched the wrong company (for example a fitness firm with a similar name), so `data/company_numbers.csv` fixes them by hand.

## Limitations

- 25 deals, of which 12 are clean. Every percentage is indicative only.
- All targets are UK-listed, so private targets are untested.
- The target descriptions were written for this project and would benefit from a check against each company's annual report.
- Yahoo Finance data comes through `yfinance`, an unofficial library. Older balance sheets are often missing, so some pre-2022 buyers fall back to a market-cap rule.
- The deal size used for the affordability check is a flat 12x EBITDA. Sector-specific precedent multiples would be better.
- There is no acquisition track-record factor, because no free source of PE portfolio data was available.
- One model, `gemini-3.1-flash-lite`, on Google's free tier.

## How to run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# .env needs COMPANIES_HOUSE_API_KEY=... and GEMINI_API_KEY=...

python src/check_deals.py                  # validate the dataset
python src/closed_book_check.py            # contamination check -> outputs/closed_book_results.csv
python src/profile.py                      # anonymised profiles -> outputs/profiles.json
python src/agent.py D014 --reveal          # one deal by hand
python src/rank.py D014 --reveal           # with the ability-to-pay filter
python src/backtest.py                     # full backtest -> outputs/backtest_summary.md
python src/backtest.py --v2                # v2 with the PE-only call
```

## Repository

```
data/       deals.csv, candidates.csv (including rejected deals and why), company_numbers.csv, cache/
src/        profile, agent, financials, rank, backtest, closed_book_check, check_deals, find_accounts
outputs/    profiles, agent runs, ranked lists, backtest results
docs/       project brief and two-page summary
```

Public data only. Every number in the outputs comes from a filing, an API or a calculation in code, never from the language model.
