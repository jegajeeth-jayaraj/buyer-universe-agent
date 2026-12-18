# Backtest results

Model: `gemini-3.1-flash-lite`, agent v2 (v1 + PE-only call, interleaved). 25 deals; 12 clean, 13 contaminated.

## Agent (after affordability filter)

| Group | Deals | Top 1 | Top 5 | Top 10 | In final list |
|---|---|---|---|---|---|
| Clean (model didn't know buyer) | 12 | 1/12 (8%) | 2/12 (17%) | 2/12 (17%) | 2/12 (17%) |
| Contaminated (model knew buyer) | 13 | 2/13 (15%) | 6/13 (46%) | 6/13 (46%) | 7/13 (54%) |
| All deals | 25 | 3/25 (12%) | 8/25 (32%) | 8/25 (32%) | 9/25 (36%) |
| Clean, strategic buyer | 5 | 1/5 (20%) | 1/5 (20%) | 1/5 (20%) | 1/5 (20%) |
| Clean, PE buyer | 7 | 0/7 (0%) | 1/7 (14%) | 1/7 (14%) | 1/7 (14%) |

## Baseline: 10 largest listed companies in the sector

| Group | Deals | Top 1 | Top 5 | Top 10 | In final list |
|---|---|---|---|---|---|
| Clean (model didn't know buyer) | 12 | 0/12 (0%) | 1/12 (8%) | 2/12 (17%) | 2/12 (17%) |
| Contaminated (model knew buyer) | 13 | 0/13 (0%) | 1/13 (8%) | 3/13 (23%) | 3/13 (23%) |
| All deals | 25 | 0/25 (0%) | 2/25 (8%) | 5/25 (20%) | 5/25 (20%) |
| Clean, strategic buyer | 5 | 0/5 (0%) | 1/5 (20%) | 2/5 (40%) | 2/5 (40%) |
| Clean, PE buyer | 7 | 0/7 (0%) | 0/7 (0%) | 0/7 (0%) | 0/7 (0%) |

## Why the clean misses happened (automatic first guess)

| Reason | Deals |
|---|---|
| cross-border PE buyer missed | 5 |
| cross-border strategic buyer missed | 3 |
| UK strategic buyer missed | 1 |
| UK PE buyer missed | 1 |

Deals where the model named the target itself (anonymisation leak): 14

Small sample: treat every percentage as indicative only.
