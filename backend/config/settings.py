"""Configuration, read from the environment, .env.local and .env."""

from __future__ import annotations

import os
import secrets
from functools import cached_property
from pathlib import Path
from typing import List, Optional

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT_DIR = Path(__file__).resolve().parents[2]

# Value shipped in older .env.example files. Treated as "unset" so it is never used to sign anything.
LEGACY_DEFAULT_SECRET = "pitch-coach-local-session-secret-key-32chars"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(str(ROOT_DIR / ".env.local"), str(ROOT_DIR / ".env")),
        env_file_encoding="utf-8",
        env_ignore_empty=True,
        extra="ignore",
    )

    # Server
    host: str = Field(default="0.0.0.0", alias="HOST")
    port: int = Field(default=8000, alias="PORT")
    debug: bool = Field(default=False, alias="DEBUG")
    secret_key_env: Optional[str] = Field(default=None, alias="SECRET_KEY")
    data_dir: str = Field(default=str(ROOT_DIR / "data"), alias="DATA_DIR")
    cors_origins: List[str] = Field(default=["http://localhost:5173", "http://127.0.0.1:5173"], alias="CORS_ORIGINS")
    # The address people and chat apps use. Chat apps only connect to https addresses.
    public_url_env: str = Field(default="http://localhost:8000", alias="PUBLIC_URL")

    # PostgreSQL in Docker, SQLite otherwise
    database_url: str = Field(default="sqlite:///" + str(ROOT_DIR / "data" / "pitch_coach.db"), alias="DATABASE_URL")

    # Speech to text: Groq, or any service with OpenAI's /audio/transcriptions endpoint
    stt_base_url: str = Field(default="https://api.groq.com/openai/v1", alias="STT_BASE_URL")
    stt_api_key: Optional[str] = Field(default=None, validation_alias=AliasChoices("STT_API_KEY", "GROQ_API_KEY"))
    stt_model: str = Field(default="whisper-large-v3", alias="STT_MODEL")
    # Optional: your own Whisper server, tried first. The service above is then the backup
    stt_own_base_url: Optional[str] = Field(default=None, alias="STT_OWN_BASE_URL")
    stt_own_api_key: Optional[str] = Field(default=None, alias="STT_OWN_API_KEY")
    stt_own_model: str = Field(default="whisper-large-v3", alias="STT_OWN_MODEL")
    stt_own_proxy: Optional[str] = Field(default=None, alias="STT_OWN_PROXY")

    # Longer recordings are cut here: transcription is billed by the minute. The longest target length on the site is 60 too
    max_take_minutes: int = Field(default=60, alias="MAX_TAKE_MINUTES")

    @property
    def public_url(self) -> str:
        return self.public_url_env.rstrip("/")

    @property
    def secure_cookies(self) -> bool:
        return self.public_url.startswith("https://")

    @cached_property
    def secret_key(self) -> str:
        """SECRET_KEY from the environment, or a random key persisted to <data_dir>/secret.key."""
        if self.secret_key_env and self.secret_key_env != LEGACY_DEFAULT_SECRET:
            return self.secret_key_env

        key_file = Path(self.data_dir) / "secret.key"
        if key_file.exists():
            return key_file.read_text(encoding="utf-8").strip()

        key_file.parent.mkdir(parents=True, exist_ok=True)
        key = secrets.token_urlsafe(48)
        fd = os.open(str(key_file), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(key)
        return key


settings = Settings()
