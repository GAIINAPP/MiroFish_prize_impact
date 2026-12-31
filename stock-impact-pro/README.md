# stock-impact-pro

Completely standalone, **zero-MiroFish, zero-Zep, CPU-only** stock price-impact prediction engine upgraded for **minimum compute**, **higher calibrated accuracy**, and **minimum cost**.

## Upgrades Over Naive Approaches (and Over v1 `stock-impact-lite`)

| Upgrade | Constraint It Improves |
| --- | --- |
| **Zero MiroFish / Zero Zep / Zero OpenCV** | **Compute & Cost** — single small CPU process, \$0 graph SaaS, no pixel loss |
| **Pooled Multi-Stock Global Model** | **Accuracy** — trains one shared model across the entire stock universe (6x–50x more rows!) |
| **Benchmark Relative-Strength Features** (`rel_ret_*`, `beta_20d`) | **Accuracy** — isolates *stock-specific news impact* from broad market moves |
| **Adaptive Volatility-Scaled Deadzone** | **Accuracy** — adapts `up/flat/down` threshold to each stock's realized volatility |
| **Hybrid Ensemble** (LightGBM/HGB + L2 Logistic/Ridge) | **Accuracy** — smoother, lower-variance predictions on noisy financial data |
| **Temperature Probability Calibration** | **Accuracy** — minimizes out-of-sample log-loss (stops overconfident 93% guesses) |
| **Split Conformal 80% Return Bands** | **Accuracy & Trust** — adjusts `[p10, p90]` so real unseen returns actually fall inside ~80% of the time |
| **Built-in SQLite Store** (+ optional Postgres `schema.sql`) | **Cost & Ops** — zero-setup local persistence for graph & prediction cache |
| **0–3 Cached LLM Calls** (Bull / Bear / Verdict) | **Cost & UX** — rich analyst brief + Q&A without 100–400+ agent simulation calls |

## Quick Start (100% Free Offline)

```bash
cd stock-impact-pro

# 1. Run calibrated forecast (trains pooled global ensemble automatically)
python3 -m app.cli demo --symbol RELIANCE --horizon 5

# 2. Multi-horizon walk-forward backtest (shows conformal coverage & Brier improvement)
python3 -m app.cli backtest --horizons 1,5,20

# 3. Run unit tests
python3 -m unittest discover -s tests -v

# 4. Launch interactive dashboard at http://localhost:8096
python3 -m app.cli serve --port 8096
```

## Connect Real Postgres + Gemini Flash

```bash
cp .env.example .env
# Fill DATABASE_URL (and optionally BENCHMARK_SYMBOL, LLM_API_KEY)
pip install -r requirements.txt
psql "$DATABASE_URL" -f app/schema.sql   # optional: persist graph & cache in Postgres
uvicorn app.api:app --reload --port 8096
```

