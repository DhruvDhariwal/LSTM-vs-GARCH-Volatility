# LSTM vs GARCH — Volatility Forecasting Comparison

This project compares **deep learning (LSTM)** and **econometric (GARCH)** models for **one-step-ahead volatility forecasting** using historical financial time series data (default: Apple Inc. — AAPL).

It’s designed as a **fully reproducible research notebook** for quant finance and time-series analysis enthusiasts.

---

## Project Overview

Both **GARCH** and **LSTM** attempt to capture volatility clustering — the tendency for large changes in returns to cluster together — but approach it differently:

| Model | Type | Strengths | Weaknesses |
| :--- | :--- | :--- | :--- |
| **GARCH(p, q)** | Statistical | Interpretable parameters, simple to fit | Assumes linear variance structure |
| **LSTM** | Deep Learning | Learns nonlinear patterns, handles exogenous features | Requires more data, less interpretable |

This notebook walks through **data preprocessing**, **feature engineering**, **model training**, **evaluation**, and **visualization** to provide an apples-to-apples comparison.

---


