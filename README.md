# Comparative Forecasting of Global Banking Stocks
**Time series analysis and volatility forecasting for JPMorgan Chase, ICBC, and Barclays using ARIMA, GARCH, and machine learning models.**

---

## Overview
This project analyzes and forecasts the stock return behavior and volatility of three major international banks across different global markets. The study initially explores direct return forecasting via ARIMA, then pivots to volatility forecasting using GARCH and ML models after confirming that returns behave similarly to white noise. The final goal is a comparative evaluation of statistical and machine learning approaches for financial time series forecasting.

> This was the final project for **DS207 — Time Series Forecasting** at the **American University of Armenia**.

---

## Dataset
- **Source:** [Stooq Financial Database](https://stooq.com/)
- **Banks:** JPMorgan Chase (US), ICBC (China), Barclays (UK)
- **Period:** January 2020 – April 2026 (daily closing prices)
- **Target variable:** Logarithmic returns — `rt = log(Pt) - log(Pt-1)`

> Data from before 2020 was excluded to avoid extreme structural shocks (e.g., 2008 financial crisis, COVID-19).

---

## Pipeline

1. **Preprocessing** — Parse dates, extract closing prices, compute log-returns, 20-day moving average & rolling std, drop NaNs
2. **EDA** — Price trends, log-return plots, normalized price comparison across banks
3. **Stationarity Testing** — ADF test confirms prices are non-stationary; log-returns are stationary
4. **ACF / PACF Analysis** — Weak autocorrelation in returns confirms white-noise behavior; volatility clustering is visible
5. **ARIMA Modeling** — AIC grid search over (p, 0, q); residual diagnostics via Ljung-Box test and QQ-plots
6. **GARCH Modeling** — AIC-based model selection; rolling forecasting of conditional variance
7. **ML Volatility Forecasting** — Absolute returns used as realized volatility proxy; lagged features fed into RF, SVR, XGBoost
8. **Rolling Forecast Evaluation** — Models updated sequentially as new observations arrive; evaluated on final 30 observations

---

## Models

| Approach | Models |
|----------|--------|
| Statistical (Returns) | ARIMA (d=0, AIC-selected p, q) |
| Statistical (Volatility) | GARCH (AIC-selected orders) |
| Machine Learning (Volatility) | Random Forest, Support Vector Regression (SVR), XGBoost |

**Evaluation metrics:** RMSE and MAE on the held-out test set (last 30 observations, temporal order preserved).

---

## Key Results
- **Return forecasting** was largely unsuccessful — ARIMA models produced low numerical error but failed to capture return dynamics, consistent with the weak autocorrelation (near white noise) found during EDA
- **Volatility forecasting** was substantially more successful — GARCH models captured clustering and persistence patterns across all three banks
- **SVR** achieved the lowest RMSE in two of the three banks; Random Forest and XGBoost also performed competitively
- **Barclays** exhibited the highest forecasting difficulty and largest volatility swings; **ICBC** was the most stable across the analysis period
- Heavy-tailed residuals (confirmed via QQ-plots) indicate that extreme market events continue to reduce forecast accuracy even after volatility modeling

---

## Requirements

```bash
pip install pandas numpy matplotlib seaborn scipy statsmodels scikit-learn xgboost arch
```

> This notebook was developed in **Google Colab** and loads data from Google Drive. Dataset paths will need to be updated if running locally.

---

## Usage

1. Mount Google Drive and update the `raw_path` variable to your dataset directory
2. Run cells sequentially — preprocessing, EDA, stationarity tests, ARIMA, GARCH, then ML models
3. All visualizations and cleaned CSVs are saved back to Google Drive automatically

---

## Limitations
- Returns behave similarly to white noise, making direct price direction prediction unreliable
- ML forecasting improvements were moderate due to market noise and unpredictable shocks
- Models were trained on univariate series; no external variables (volume, macro indicators) were included

---

## Future Work
- Asymmetric volatility models (e.g., GJR-GARCH, EGARCH)
- Multivariate models to capture inter-bank dependencies
- Deep learning approaches (LSTM, GRU) with larger datasets
- Incorporation of trading volume, macroeconomic indicators, or sentiment data

---

## References
1. Stooq Financial Database — https://stooq.com/

---

## Author
**Arno Barzegarnazari**  
American University of Armenia — B.S. in Data Science
