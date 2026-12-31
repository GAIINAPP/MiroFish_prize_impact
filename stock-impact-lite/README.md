# stock-impact-lite

Fresh, standalone, **CPU-only, zero-Zep** stock price-impact prediction project designed for:
- **Minimum compute** (runs on a basic CPU box or laptop)
- **Measurable accuracy** (purged walk-forward LightGBM / HistGradientBoosting + quantile bands)
- **Least expensive** (0–3 LLM calls per stock, cached; **\$0** Zep Cloud cost)
- **Premium features** (direction probabilities, P10/P50/P90 return band, SHAP/z-score drivers, historical analogs, interactive knowledge graph, Bull/Bear/Verdict debate, grounded Q&A)

## Project Structure

```text
stock-impact-lite/
├── app/
│   ├── config.py        # .env settings
│   ├── schema.sql       # Zero-Zep Postgres tables (entities, edges, cache)
│   ├── db.py            # Live Postgres reader + offline synthetic demo data
│   ├── features.py      # 26 causal OHLCV + time-decayed news features
│   ├── model.py         # LightGBM / sklearn HGB + purged walk-forward CV + SHAP/z-score
│   ├── analog.py        # Non-overlapping cosine-similarity historical analogs
│   ├── local_graph.py   # Zero-Zep knowledge graph (NetworkX / stdlib fallback)
│   ├── analyst.py       # 3-call Bull / Bear / Verdict (Gemini Flash) + offline fallback + chat
│   ├── pipeline.py      # Orchestrator + .joblib persistence + TTL cache
│   ├── api.py           # FastAPI server (:8095) serving API + static dashboard
│   ├── cli.py           # demo | backtest | serve (FastAPI or zero-dep stdlib HTTP)
│   └── static/index.html # Built-in interactive test dashboard
├── tests/
│   └── test_pipeline.py
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── .env.example
```

## Quick Start (Zero DB, Zero Zep, Zero API Key)

```bash
cd stock-impact-lite

# 1. Run end-to-end demo prediction
python3 -m app.cli demo --symbol RELIANCE --horizon 5

# 2. Run multi-horizon walk-forward backtest
python3 -m app.cli backtest --symbol RELIANCE --horizons 1,5,20

# 3. Run unit tests
python3 -m unittest discover -s tests -v

# 4. Launch interactive web dashboard (http://localhost:8095)
python3 -m app.cli serve --port 8095
```

## Connect Real Postgres + Gemini Flash

```bash
cp .env.example .env
# Fill in DATABASE_URL and LLM_API_KEY (ZEP_API_KEY is NOT needed)
pip install -r requirements.txt

# Optional: persist zero-Zep graph & prediction cache inside Postgres
psql "$DATABASE_URL" -f app/schema.sql

# Start FastAPI production server
uvicorn app.api:app --reload --port 8095
```

## API Endpoints

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/` | Interactive test dashboard |
| `GET` | `/health` | Service status, backend mode (`live_postgres` vs `synthetic_demo`), `zep_required: false` |
| `POST` | `/train` | Train + purged walk-forward evaluate model for a symbol |
| `POST` | `/predict` | Full forecast, P10/P50/P90 band, drivers, analogs, graph, Bull/Bear brief (cached) |
| `GET` | `/graph/{symbol}` | D3-ready zero-Zep local knowledge graph |
| `POST` | `/chat` | Grounded Q&A over a symbol's prediction snapshot |

