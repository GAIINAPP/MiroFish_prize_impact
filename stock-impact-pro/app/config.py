"""Environment settings for stock-impact-pro."""
from __future__ import annotations

import os
from dataclasses import dataclass, field


def _load_dotenv() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    env_path = os.path.join(os.path.dirname(__file__), "..", ".env")
    if os.path.exists(env_path):
        load_dotenv(env_path, override=False)
    else:
        load_dotenv(override=False)


_load_dotenv()


DEFAULT_UNIVERSE = ["RELIANCE", "TCS", "INFY", "HDFCBANK", "ICICIBANK", "TATAMOTORS"]


@dataclass
class Settings:
    database_url: str = field(default_factory=lambda: os.environ.get("DATABASE_URL", ""))
    benchmark_symbol: str = field(default_factory=lambda: os.environ.get("BENCHMARK_SYMBOL", ""))

    llm_api_key: str = field(default_factory=lambda: os.environ.get("LLM_API_KEY", ""))
    llm_base_url: str = field(
        default_factory=lambda: os.environ.get(
            "LLM_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/"
        )
    )
    llm_model_name: str = field(
        default_factory=lambda: os.environ.get("LLM_MODEL_NAME", "gemini-2.5-flash")
    )

    sqlite_store_path: str = field(
        default_factory=lambda: os.environ.get(
            "SQLITE_STORE_PATH",
            os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data", "impact_store.db")),
        )
    )
    enable_pg_persistence: bool = field(
        default_factory=lambda: os.environ.get("ENABLE_PG_PERSISTENCE", "false").lower() == "true"
    )

    default_horizon_days: int = field(default_factory=lambda: int(os.environ.get("DEFAULT_HORIZON_DAYS", "5")))
    price_history_days: int = field(default_factory=lambda: int(os.environ.get("PRICE_HISTORY_DAYS", "750")))
    news_limit: int = field(default_factory=lambda: int(os.environ.get("NEWS_LIMIT", "250")))
    analog_top_k: int = field(default_factory=lambda: int(os.environ.get("ANALOG_TOP_K", "5")))

    model_dir: str = field(
        default_factory=lambda: os.environ.get(
            "MODEL_DIR",
            os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "artifacts")),
        )
    )
    cache_ttl_seconds: int = field(default_factory=lambda: int(os.environ.get("CACHE_TTL_SECONDS", "21600")))
    port: int = field(default_factory=lambda: int(os.environ.get("PORT", "8096")))


settings = Settings()

