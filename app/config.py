from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
        protected_namespaces=("settings_",),
    )

    database_url: str = "postgresql+asyncpg://postgres:postgres@localhost:5432/job_matcher_dev"
    embedding_model_name: str = "all-MiniLM-L6-v2"
    faiss_index_path: str = "./volumes/faiss/index.bin"
    model_registry_path: str = "./volumes/models"
    retrain_threshold_n: int = 100
    regression_tolerance: float = 0.02
    match_confidence_threshold: float = 0.5
    target_precision_at_10: float = 0.7
    log_level: str = "INFO"
    faiss_snapshot_interval_sec: int = 300
    cache_ttl_seconds: int = 3600
    admin_token: str = "secret-token"
    app_env: str = "dev"
    api_host: str = "127.0.0.1"
    api_port: int = 8000
    max_concurrent_ingestions: int = 5


settings = Settings()
