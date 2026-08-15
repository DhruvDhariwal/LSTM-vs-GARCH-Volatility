# Forecasting Realised Volatility: LSTM vs GARCH

An out-of-sample comparison of an **LSTM** against **GARCH(1,1) with Student-t
innovations** for forecasting realised volatility, at 1-, 5- and 21-day horizons,
across four assets (AAPL, SPY, JPM, XOM) over ten years of walk-forward
evaluation — **2,494 out-of-sample forecasts per asset per horizon**.

---

## Result

| horizon | GARCH(1,1)-t | LSTM | LSTM gain | assets won | significant (DM p<0.05) |
|---|---|---|---|---|---|
| **h = 1 day** | 0.4919 | **0.4203** | **+14.1%** | 4 / 4 | **4 / 4** |
| h = 5 days | 0.3733 | 0.3523 | +5.6% | 4 / 4 | 1 / 4 |
| h = 21 days | 0.4289 | 0.4540 | −6.0% | 0 / 4 | 0 / 4 |

*QLIKE loss, lower is better. Gains are the mean of per-asset improvements.*

At the **daily horizon the LSTM is decisively better** — better on every asset,
significant on every asset (p < 0.02), with log-vol R² of **0.45 vs 0.36** and
log-vol RMSE **0.407 vs 0.439**:

| asset | GARCH(1,1)-t | LSTM | gain | DM p |
|---|---|---|---|---|
| AAPL | 0.6141 | 0.4977 | +19.0% | 0.0008 |
| JPM | 0.4995 | 0.4320 | +13.5% | 0.0154 |
| SPY | 0.4767 | 0.4144 | +13.1% | 0.0127 |
| XOM | 0.3775 | 0.3373 | +10.7% | 0.0001 |

**The advantage is horizon-specific and reverses.** By 21 days GARCH is better on
all four assets. Long horizons are dominated by the slow-moving level of
volatility, which a parsimonious variance recursion captures as well as anything;
the short-run dynamics a sequence model can learn have decayed by then.

### Context: GARCH is not the only benchmark

The study also runs a random walk, EWMA (RiskMetrics), GJR-GARCH, HAR-RV and
HAR-X, because a model that beats GARCH but loses to a linear regression has not
demonstrated what it appears to. QLIKE relative to HAR, averaged across assets:

| model | h = 1 | h = 5 | h = 21 |
|---|---|---|---|
| HAR-X + LSTM | **+7.1%** | +3.4% | −2.0% |
| LSTM | +5.4% | −5.1% | −7.7% |
| HAR-X | +3.2% | **+4.0%** | −4.9% |
| GJR-GARCH-t | −6.1% | −7.1% | −0.0% |
| GARCH(1,1)-t | −10.2% | −11.4% | −1.9% |
| EWMA | −17.8% | −18.8% | −11.3% |
| Random walk | −23.2% | −12.9% | −13.5% |

HAR-RV — OLS on three trailing averages — beats GARCH on all four assets at h=1
(p ≤ 0.002), and the LSTM does **not** significantly beat HAR at any horizon.
Most of the LSTM's margin over GARCH comes from a better representation of
volatility's long memory, which a three-term regression also achieves. Where the
network does add value is in **combination**: the HAR-X + LSTM blend is the only
model that beats HAR significantly (2 of 4 assets at h=1) while never losing
significantly anywhere.

---

## Method

**Target.** Annualised realised volatility over `(t, t+h]`:

```
y_t^(h) = sqrt( (252/h) * sum_{i=1..h} v_{t+i} )
```

Indexed at `t` but built entirely from `t+1 … t+h`, so it has no overlap with any
feature. Modelled in logs (log RV is near-Gaussian).

**Variance proxy.** `rv_gk` = squared overnight return + Garman-Klass intraday
variance. Same estimand as the squared close-to-close return (mean-variance ratio
**1.059**) with far less measurement noise (log-jitter ratio **0.31**, lag-1
autocorrelation 0.57 vs 0.10). Headline results are repeated on the squared-return
proxy as a robustness check.

**Models.** LSTM (48 units, 60-day sequences, 16 causal features, 2-seed
averaged) and GARCH(1,1)-t, plus random walk, EWMA(λ=0.94), GJR-GARCH-t, HAR,
HAR-X and a HAR-X+LSTM blend.

The LSTM predicts a **residual on top of the persistence anchor**, head
initialised near zero — so it begins as the random-walk baseline and learns only
the deviation from persistence, rather than spending capacity rediscovering that
volatility is autocorrelated.

GARCH is aggregated to h days analytically from the fitted parameters
(`E[σ²_{t+k}] = σ̄² + π^{k-1}(σ²_{t+1} − σ̄²)`), which keeps the one-step-ahead
conditioning explicit and testable.

**Protocol.** Ten expanding folds per asset; all models refit at the same
boundaries on the same information:

```
[ ............ estimate ............ | calib |  ==== test ==== ]
0                              val_start     fs              fe
```

- parameters estimated on `[0, val_start)`
- Mincer-Zarnowitz calibration fitted on `[val_start, fs)`, applied identically to
  every model so median-vs-mean differences between model families cannot
  advantage one of them
- scoring only on `[fs, fe)`
- **purging**: rows within `max(h) = 21` days of a boundary are dropped, since
  their targets are built from returns on the other side

**Metrics.** QLIKE and MSE on variance — the two losses Patton (2011) shows are
robust to noise in the volatility proxy; plain RMSE on volatility is not — plus
log-vol R² and Mincer-Zarnowitz coefficients. Model comparison by Diebold-Mariano
with Newey-West HAC errors and the Harvey-Leybourne-Newbold correction, which is
required because overlapping h-day targets make loss differentials strongly
autocorrelated.

**Leakage tests.** Section 6 runs 10 automated checks before any result is
produced, including a perturbation test that corrupts the entire future of the
price series and requires no feature at time `t` to move by more than 1e-9.

---

## Diagnostics

The fitted models behave as theory predicts, which is a check that the plumbing
is right:

- GARCH persistence **0.982-0.997** across assets (volatility clustering).
- GJR leverage term `γ > 0` everywhere; for SPY the ARCH term collapses to
  `α ≈ 0` with `γ ≈ 0.23` — the index's variance responds almost only to
  *negative* shocks.
- HAR weights shift from daily to monthly as the horizon grows (`b_d`: 0.250 →
  0.126, `b_m`: 0.327 → 0.389 for h = 1 → 21), the long-memory behaviour the
  model is designed to capture.

**Risk relevance.** Each model's 1-day forecast is turned into a 99% VaR and
backtested (Kupiec, Christoffersen). Every model *under*-states tail risk —
breach rates 1.16-2.05% against a 1% target, and on SPY every model fails
unconditional coverage. The binding constraint is the Student-t(6) innovation
assumption rather than the volatility forecast.

---

## Layout

```
LSTM_vs_GARCH_Volatility.ipynb    self-contained notebook (Colab-ready)
outputs_volforecast/
    lstm_vs_garch_head2head.csv   the headline comparison
    scores.csv                    all models: losses + DM tests
    var_backtest.csv              VaR coverage tests
    forecast_timeseries.png
    qlike_by_model.png
```

## Running it

```bash
pip install -r requirements.txt
jupyter notebook LSTM_vs_GARCH_Volatility.ipynb
```

Runs top-to-bottom on CPU in roughly 40 minutes, dominated by LSTM refits
(10 folds × 2 seeds × 4 assets). Section 6 should print 10 `PASS` lines before
any result is worth reading.

---

## Limitations

- **Daily OHLC caps the achievable R² near 0.45.** The dominant error source is
  proxy noise, not model error; 5-minute realised variance would sharpen both the
  target and the features.
- No implied-volatility input (VIX carries forward-looking information no
  backward-looking model can reconstruct).
- Point forecasts only; the VaR results argue for modelling the full conditional
  density.
- Pairwise DM tests do not control the multiple-comparison problem across eight
  models — a Model Confidence Set (Hansen et al. 2011) would.

## References

Corsi (2009) · Patton (2011) · Garman & Klass (1980) · Yang & Zhang (2000) ·
Bollerslev (1986) · Glosten, Jagannathan & Runkle (1993) ·
Barndorff-Nielsen, Kinnebrock & Shephard (2010) · Diebold & Mariano (1995) ·
Harvey, Leybourne & Newbold (1997) · Newey & West (1987) · Kupiec (1995) ·
Christoffersen (1998) · Andersen, Bollerslev, Diebold & Ebens (2001) ·
Lopez de Prado (2018)
