from functools import lru_cache
from typing import Any, cast

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    api_access_secret: SecretStr = Field(min_length=32)
    api_requests_per_minute: int = Field(default=60, ge=1)
    api_queries_per_minute: int = Field(default=10, ge=1)
    api_max_body_bytes: int = Field(default=16384, ge=1024)
    api_body_timeout_seconds: float = Field(default=10, gt=0)
    cors_allow_origins: str = ""
    anthropic_api_key: SecretStr
    llm_model: str
    database_url: SecretStr
    voyage_api_key: SecretStr
    embedding_model: str = "voyage-4"
    chunk_size: int = Field(default=1000, gt=0)
    llm_max_output_tokens: int = Field(default=4096, ge=256, le=16000)
    retrieval_max_distance: float = Field(default=0.5, ge=0, le=2)
    retrieval_out_of_scope_distance: float = Field(default=0.65, ge=0, le=2)
    # Clave del panel de calidad (GET /quality/summary). Sin ella el endpoint no existe.
    quality_access_key: SecretStr | None = Field(default=None, min_length=16)

    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    @field_validator("quality_access_key", mode="before")
    @classmethod
    def blank_quality_key_is_unset(cls, value: object) -> object:
        # `QUALITY_ACCESS_KEY=` vacía (como en .env.example) apaga el panel.
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @property
    def parsed_cors_origins(self) -> list[str]:
        return [o.strip() for o in self.cors_allow_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    loaded: Settings = cast(Any, Settings)()
    return loaded
