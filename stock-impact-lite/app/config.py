"""Environment configuration for stock-impact-lite."""
from __future__ import annotations

import os
from dataclasses import dataclass, field


def _load_dotenv() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    local_env = os.path.join(os.path.dirname(__file__), "..", ".env")
    if os.path.exists(local_env):
        load_dotenv(local_env, override=False)
    else:
        load_dotenv(override=False)


_load_dotenv()


@dataclass
class Settings:
    database_url: str = field(default_factory=lambda: os.environ.get("DATABASE_URL", ""))

    llm_api_key: str = field(default_factory=lambda: os.environ.get("LLM_API_KEY", ""))
    llm_base_url: str = field(
        default_factory=lambda: os.environ.get(
            "LLM_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/"
        )
    )
    llm_model_name: str = field(
        default_factory=lambda: os.environ.get("LLM_MODEL_NAME", "gemini-2.5-flash")
    )

    default_horizon_days: int = field(
        default_factory=lambda: int(os.environ.get("DEFAULT_HORIZON_DAYS", "5"))
    )
    price_history_days: int = field(
        default_factory=lambda: int(os.environ.get("PRICE_HISTORY_DAYS", "750"))
    )
    news_limit: int = field(
        default_factory=lambda: int(os.environ.get("NEWS_LIMIT", "250"))
    )
    flat_threshold_pct: float = field(
        default_factory=lambda: float(os.environ.get("FLAT_THRESHOLD_PCT", "1.0"))
    )
    analog_top_k: int = field(
        default_factory=lambda: int(os.environ.get("ANALOG_TOP_K", "5"))
    )

    model_dir: str = field(
        default_factory=lambda: os.environ.get(
            "MODEL_DIR",
            os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "artifacts")),
        )
    )
    enable_pg_persistence: bool = field(
        default_factory=lambda: os.environ.get("ENABLE_PG_PERSISTENCE", "false").lower() == "true"
    )
    cache_ttl_seconds: int = field(
        default_factory=lambda: int(os.environ.get("CACHE_TTL_SECONDS", "21600"))
    )
    port: int = field(default_factory=lambda: int(os.environ.get("PORT", "8095")))


settings = Settings()

