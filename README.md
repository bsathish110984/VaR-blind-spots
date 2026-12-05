# What VaR misses: fat tails and volatility clusters

A **simulated case study** from a Working Professional's risk desk. A $10M portfolio reports a normal-model Value at Risk. How well does it hold up when returns have fat tails and volatility clusters? All data is synthetic.

![VaR breaches per year and losses beyond VaR](var_blind_spots.png)

## Setup
- Daily returns from a GARCH(1,1) model with Student-t(5) shocks, average daily volatility 1%
- 250,000 days, cut into 1,000 years of 250 days (seed 42)
- Normal-model VaR from the average volatility: 95% = $164,485; 99% = $232,635

## Results
| Check | Result |
|---|---|
| 95% VaR breach rate | 3.80% (expected 5%) |
| 99% VaR breach rate | 1.54% (expected 1%) |
| Kupiec test, 99% | 630 (5% critical value 3.84): rejected |
| 99% breaches per year | 3.8 on average (expected 2.5) |
| Years in Basel-style zones | green 70%, yellow 22%, red 9% |
| Breaches within 5 days of the previous one | 28% |
| Average loss on 99% breach days | $339k vs $267k predicted by the normal model |
| Worst day | $1.74M, about 7.5 times the 99% VaR |

## Response
1. Report expected shortfall and stress losses next to VaR, not VaR alone.
2. Monitor breaches by year and for clustering, not just the average rate.
3. Use fat-tailed distributions and scenarios for tail risk.

A volatility-aware VaR (EWMA, lambda 0.94, still assuming normal shocks) reduced clustering (28% to 10% within 5 days) but its 99% breach rate was **1.91%**, worse than the static 1.54%. It is not a fix for fat tails on its own.

## Run it
```bash
pip install -r requirements.txt
python var_blind_spots_sim.py
```

## Limits
One synthetic portfolio and one seed, no position changes, one-day horizon, parameters chosen by hand. The Basel zones are applied loosely to 250-day windows. The normal VaR uses the true average volatility, which a real desk would have to estimate.

## Possible extensions
Historical-simulation and Student-t VaR, expected shortfall backtests, many seeds, multi-day horizons.

*For learning purposes, not financial advice.*
