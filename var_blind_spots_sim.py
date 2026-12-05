"""Simulated case: a risk team reports 95% and 99% VaR. What does it miss?
Returns are synthetic: fat tails and volatility clusters, as in real markets."""
import numpy as np
import matplotlib.pyplot as plt
from math import sqrt, log
from statistics import NormalDist

PORT, SIGMA = 10_000_000, 0.01        # $10M portfolio, 1% daily volatility on average
ALPHA_G, BETA_G, DF = 0.08, 0.90, 5   # volatility clustering (GARCH) and fat-tailed shocks
DAYS, YEAR, SEED = 250_000, 250, 42   # one long history, cut into 1,000 "years" of 250 days
N = NormalDist()

rng = np.random.default_rng(SEED)
eps = rng.standard_t(DF, DAYS) / sqrt(DF / (DF - 2))        # unit-variance fat-tailed shocks
omega = SIGMA**2 * (1 - ALPHA_G - BETA_G)
var_t, ret = np.empty(DAYS), np.empty(DAYS)
var_t[0] = SIGMA**2
for t in range(DAYS):
    ret[t] = sqrt(var_t[t]) * eps[t]
    if t + 1 < DAYS:
        var_t[t + 1] = omega + ALPHA_G * ret[t]**2 + BETA_G * var_t[t]
loss = -ret * PORT

print(f"Return std {ret.std():.3%} | excess kurtosis {((ret - ret.mean())**4).mean() / ret.var()**2 - 3:.1f}")

def report(level, label, var_series):
    br = loss > var_series
    rate = br.mean()
    idx = np.flatnonzero(br)
    near = (np.diff(idx) <= 5).mean() if len(idx) > 1 else 0
    es = loss[br].mean()
    print(f"{label:22} {level:.0%} VaR ${np.mean(var_series):>9,.0f} | breach rate {rate:5.2%} (expected {1-level:.0%}) "
          f"| avg loss on breach days ${es:>9,.0f} | worst day ${loss.max():>9,.0f} | breaches within 5 days of previous {near:.0%}")
    return br

z95, z99 = N.inv_cdf(0.95), N.inv_cdf(0.99)
static95 = np.full(DAYS, z95 * SIGMA * PORT)
static99 = np.full(DAYS, z99 * SIGMA * PORT)
b95 = report(0.95, "Normal VaR (static)", static95)
b99 = report(0.99, "Normal VaR (static)", static99)

# What a normal model says the average loss beyond VaR should be (expected shortfall)
for lv, z in ((0.95, z95), (0.99, z99)):
    es_norm = SIGMA * PORT * N.pdf(z) / (1 - lv)
    print(f"Normal-model expected shortfall at {lv:.0%}: ${es_norm:,.0f}")

# Response: volatility-aware VaR (EWMA, lambda 0.94), still assuming normal shocks
lam, ew = 0.94, np.empty(DAYS)
ew[0] = SIGMA**2
for t in range(1, DAYS):
    ew[t] = lam * ew[t - 1] + (1 - lam) * ret[t - 1]**2
ewma99 = z99 * np.sqrt(ew) * PORT
e99 = report(0.99, "EWMA VaR", ewma99)

# Kupiec proportion-of-failures test over the full history
def kupiec(x, n, p):
    pi = x / n
    return -2 * ((n - x) * log(1 - p) + x * log(p) - (n - x) * log(1 - pi) - x * log(pi))
print(f"Kupiec LR (99%, static): {kupiec(b99.sum(), DAYS, 0.01):.0f} (5% critical value 3.84)")

# Year-by-year view: breaches per 250 days at 99%
years = DAYS // YEAR
per_year = b99.reshape(years, YEAR).sum(axis=1)
per_year_e = e99.reshape(years, YEAR).sum(axis=1)
print(f"Static 99% VaR, breaches per year: mean {per_year.mean():.1f} (expected 2.5) | 10th-90th pct {np.percentile(per_year, 10):.0f}-{np.percentile(per_year, 90):.0f}")
green, yellow, red = (per_year <= 4).mean(), ((per_year >= 5) & (per_year <= 9)).mean(), (per_year >= 10).mean()
print(f"Basel-style zones, static: green {green:.0%} | yellow {yellow:.0%} | red {red:.0%}")
print(f"Years with more than 20 breaches: {(per_year > 20).mean():.1%}")
print(f"EWMA 99% VaR, breaches per year: mean {per_year_e.mean():.1f} | years with 5+: {(per_year_e >= 5).mean():.0%}")

BG, INK, MUTED, BLUE, ORANGE = "#0B1220", "#F4F6FB", "#A9B6CF", "#3987e5", "#d95926"
plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": BG, "text.color": INK,
    "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": "#33415E",
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 13})
fig, (a, b) = plt.subplots(2, 1, figsize=(8, 10), dpi=135)
fig.suptitle("What VaR misses: simulated case study", fontsize=20, fontweight="bold")
xs = np.arange(0, 21)
share = [(per_year == k).mean() * 100 for k in xs]
a.bar(xs[:5], share[:5], color=BLUE, width=0.7, label="0-4 breaches (Basel green zone)")
a.bar(xs[5:], share[5:], color=ORANGE, width=0.7, label="5+ breaches")
a.axvline(2.5, color=INK, ls=":", lw=1.5)
a.text(2.9, max(share) * 0.95, "expected: 2.5", color=INK, fontsize=12)
a.set(title="99% VaR breaches per 250-day year (normal-model VaR)", xlabel="Breaches in a year (20 or fewer shown)",
      ylabel="Share of years (%)")
a.legend(frameon=False, loc="upper right")
es99 = SIGMA * PORT * N.pdf(z99) / 0.01
labels = ["99% VaR", "Normal-model\nshortfall", "Actual avg loss\non breach days", "Worst day"]
vals = [static99[0], es99, loss[b99].mean(), loss.max()]
bars = b.bar(labels, [v / 1e3 for v in vals], color=[BLUE, BLUE, ORANGE, ORANGE], width=0.6)
b.bar_label(bars, labels=[f"${v/1e3:,.0f}k" for v in vals], padding=4, color=INK)
b.set(title="VaR vs what happens beyond it ($ thousands)", ylabel="$ thousands")
b.margins(y=0.15)
fig.tight_layout()
fig.savefig("var_blind_spots.png")
