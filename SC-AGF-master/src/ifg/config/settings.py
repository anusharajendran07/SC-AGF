"""Typed configuration and root-anchored path resolution (zero hardcoded values)."""
from __future__ import annotations

import os
import secrets
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, field_validator

try:
    from pydantic_settings import BaseSettings as _PydanticBaseSettings
    from pydantic_settings import SettingsConfigDict
    _HAS_PYDANTIC_SETTINGS = True
except ImportError:  # pragma: no cover
    _PydanticBaseSettings = BaseModel  # type: ignore[misc, assignment]
    _HAS_PYDANTIC_SETTINGS = False


def _default_project_root() -> Path:
    env_root = os.environ.get("IFG_PROJECT_ROOT")
    if env_root:
        return Path(env_root).resolve()
    return Path(__file__).resolve().parents[3]


def _parse_bool(val: Any, default: bool = False) -> bool:
    if val is None:
        return default
    if isinstance(val, bool):
        return val
    return str(val).strip().lower() in {"1", "true", "yes", "on"}


def _parse_csv_list(val: Any) -> list[str]:
    if val is None:
        return []
    if isinstance(val, list):
        return [str(x).strip() for x in val if str(x).strip()]
    return [part.strip() for part in str(val).split(",") if part.strip()]


if _HAS_PYDANTIC_SETTINGS:
    class Settings(_PydanticBaseSettings):
        """Runtime configuration loaded from environment variables and defaults."""

        model_config = SettingsConfigDict(
            env_prefix="IFG_",
            env_file=".env",
            env_file_encoding="utf-8",
            extra="ignore",
        )

        project_root: Path = Field(default_factory=_default_project_root)
        env: str = Field(default="dev")
        host: str = Field(default="127.0.0.1")
        port: int = Field(default=8000, ge=1, le=65535)
        auth_required: bool = Field(default=True)
        cookie_secure: bool = Field(default=False)
        cookie_max_age_seconds: int = Field(default=86400, ge=60)
        secret_key: str = Field(default="")
        database_url: str = Field(default="")
        cors_origins: list[str] = Field(default_factory=lambda: ["http://127.0.0.1:8000", "http://localhost:8000"])
        rate_limit_login_per_min: int = Field(default=10, ge=1)
        rate_limit_api_per_min: int = Field(default=60, ge=1)
        retention_days: int = Field(default=30, ge=1)
        max_input_chars: int = Field(default=1000, ge=10, le=10000)
        explain_max_words: int = Field(default=40, ge=5, le=500)
        explain_method: str = Field(default="occlusion")
        counterfactual_max_edits: int = Field(default=3, ge=1, le=10)
        batch_size: int = Field(default=32, ge=1, le=512)
        hf_offline: bool = Field(default=False)
        default_phone_regions: list[str] = Field(
            default_factory=lambda: ["US", "GB", "IN", "AU", "CA", "SG", "AE", "DE", "FR"]
        )
        cost_fp: float = Field(default=1.0, gt=0.0)
        cost_fn: float = Field(default=5.0, gt=0.0)
        threshold_override: float | None = Field(default=None, ge=0.0, le=1.0)
        log_level: str = Field(default="INFO")
        log_json: bool = Field(default=True)
        store_raw_history_default: bool = Field(default=False)
        enable_live_link_probe: bool = Field(default=False)
        link_probe_timeout_sec: float = Field(default=3.0, gt=0.1, le=30.0)
        batch_upload_max_rows: int = Field(default=500, ge=1, le=5000)
        batch_max_bytes: int = Field(default=1048576, ge=1024, le=10485760)
        campaign_jaccard_threshold: float = Field(default=0.45, ge=0.1, le=1.0)
        ocr_engine: str = Field(default="auto")
        llm_base_url: str = Field(default="https://integrate.api.nvidia.com/v1")
        llm_api_key: str = Field(default="")
        llm_model: str = Field(default="nvidia/nemotron-3.5-super-vl-120b-a12b")
        llm_timeout_sec: float = Field(default=45.0, gt=1.0, le=180.0)
        llm_enable_thinking: bool = Field(default=False)

        config_dir: Path | None = None
        data_dir: Path | None = None
        models_dir: Path | None = None
        results_dir: Path | None = None

        @field_validator("cors_origins", "default_phone_regions", mode="before")
        @classmethod
        def _split_list(cls, v: Any) -> list[str]:
            return _parse_csv_list(v)

        @field_validator("threshold_override", mode="before")
        @classmethod
        def _empty_float_to_none(cls, v: Any) -> Any:
            if v is None or str(v).strip() == "":
                return None
            return float(v)

        def model_post_init(self, __context: Any) -> None:
            self.project_root = Path(self.project_root).resolve()
            if self.config_dir is None:
                self.config_dir = self.project_root / "config"
            if self.data_dir is None:
                self.data_dir = self.project_root / "data"
            if self.models_dir is None:
                self.models_dir = self.project_root / "models"
            if self.results_dir is None:
                self.results_dir = self.project_root / "results"
            if not self.database_url:
                db_path = (self.data_dir / "app.db").as_posix()
                self.database_url = f"sqlite:///{db_path}"

        def resolve_secret_key(self) -> str:
            if self.secret_key and len(self.secret_key) >= 32:
                return self.secret_key
            if self.env.lower() == "prod":
                raise RuntimeError("IFG_SECRET_KEY (min 32 chars) must be configured when IFG_ENV=prod")
            key_file = self.data_dir / "secret.key"
            if self.secret_key:
                return self.secret_key
            key_file.parent.mkdir(parents=True, exist_ok=True)
            if key_file.exists():
                val = key_file.read_text(encoding="utf-8").strip()
                if val:
                    return val
            val = secrets.token_hex(32)
            key_file.write_text(val, encoding="utf-8")
            try:
                os.chmod(key_file, 0o600)
            except OSError:
                pass
            return val

        def resolve_llm_api_key(self) -> str:
            return (self.llm_api_key or os.environ.get("NVIDIA_API_KEY", "")).strip()

        def llm_configured(self) -> bool:
            return bool(self.resolve_llm_api_key())
else:  # Fallback if pydantic_settings is not installed (uses Pydantic BaseModel + os.environ)
    from pydantic import BaseModel

    def _read_dotenv(root: Path) -> dict[str, str]:
        env_file = root / ".env"
        out: dict[str, str] = {}
        if not env_file.exists():
            return out
        for line in env_file.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s or s.startswith("#") or "=" not in s:
                continue
            k, v = s.split("=", 1)
            out[k.strip()] = v.strip().strip('"').strip("'")
        return out

    class Settings(BaseModel):  # type: ignore[no-redef]
        """Runtime configuration loaded from environment variables and optional .env."""

        project_root: Path = Field(default_factory=_default_project_root)
        env: str = "dev"
        host: str = "127.0.0.1"
        port: int = Field(default=8000, ge=1, le=65535)
        auth_required: bool = True
        cookie_secure: bool = False
        cookie_max_age_seconds: int = Field(default=86400, ge=60)
        secret_key: str = ""
        database_url: str = ""
        cors_origins: list[str] = Field(default_factory=lambda: ["http://127.0.0.1:8000", "http://localhost:8000"])
        rate_limit_login_per_min: int = Field(default=10, ge=1)
        rate_limit_api_per_min: int = Field(default=60, ge=1)
        retention_days: int = Field(default=30, ge=1)
        max_input_chars: int = Field(default=1000, ge=10, le=10000)
        explain_max_words: int = Field(default=40, ge=5, le=500)
        explain_method: str = "occlusion"
        counterfactual_max_edits: int = Field(default=3, ge=1, le=10)
        batch_size: int = Field(default=32, ge=1, le=512)
        hf_offline: bool = False
        default_phone_regions: list[str] = Field(
            default_factory=lambda: ["US", "GB", "IN", "AU", "CA", "SG", "AE", "DE", "FR"]
        )
        cost_fp: float = Field(default=1.0, gt=0.0)
        cost_fn: float = Field(default=5.0, gt=0.0)
        threshold_override: float | None = Field(default=None, ge=0.0, le=1.0)
        log_level: str = "INFO"
        log_json: bool = True
        store_raw_history_default: bool = False
        enable_live_link_probe: bool = False
        link_probe_timeout_sec: float = Field(default=3.0, gt=0.1, le=30.0)
        batch_upload_max_rows: int = Field(default=500, ge=1, le=5000)
        batch_max_bytes: int = Field(default=1048576, ge=1024, le=10485760)
        campaign_jaccard_threshold: float = Field(default=0.45, ge=0.1, le=1.0)
        ocr_engine: str = "auto"
        llm_base_url: str = "https://integrate.api.nvidia.com/v1"
        llm_api_key: str = ""
        llm_model: str = "nvidia/nemotron-3.5-super-vl-120b-a12b"
        llm_timeout_sec: float = Field(default=45.0, gt=1.0, le=180.0)
        llm_enable_thinking: bool = False

        config_dir: Path | None = None
        data_dir: Path | None = None
        models_dir: Path | None = None
        results_dir: Path | None = None

        @classmethod
        def from_env(cls) -> "Settings":
            root = _default_project_root()
            dotenv = _read_dotenv(root)

            def get(name: str, default: Any = None) -> Any:
                key = f"IFG_{name.upper()}"
                if key in os.environ:
                    return os.environ[key]
                if key in dotenv:
                    return dotenv[key]
                return default

            thr_raw = get("THRESHOLD_OVERRIDE")
            thr_val = float(thr_raw) if thr_raw not in (None, "") else None
            kwargs: dict[str, Any] = {
                "project_root": root,
                "env": get("ENV", "dev"),
                "host": get("HOST", "127.0.0.1"),
                "port": int(get("PORT", 8000)),
                "auth_required": _parse_bool(get("AUTH_REQUIRED"), True),
                "cookie_secure": _parse_bool(get("COOKIE_SECURE"), False),
                "cookie_max_age_seconds": int(get("COOKIE_MAX_AGE_SECONDS", 86400)),
                "secret_key": get("SECRET_KEY", ""),
                "database_url": get("DATABASE_URL", ""),
                "cors_origins": _parse_csv_list(get("CORS_ORIGINS", "http://127.0.0.1:8000,http://localhost:8000")),
                "rate_limit_login_per_min": int(get("RATE_LIMIT_LOGIN_PER_MIN", 10)),
                "rate_limit_api_per_min": int(get("RATE_LIMIT_API_PER_MIN", 60)),
                "retention_days": int(get("RETENTION_DAYS", 30)),
                "max_input_chars": int(get("MAX_INPUT_CHARS", 1000)),
                "explain_max_words": int(get("EXPLAIN_MAX_WORDS", 40)),
                "explain_method": get("EXPLAIN_METHOD", "occlusion"),
                "counterfactual_max_edits": int(get("COUNTERFACTUAL_MAX_EDITS", 3)),
                "batch_size": int(get("BATCH_SIZE", 32)),
                "hf_offline": _parse_bool(get("HF_OFFLINE"), False),
                "default_phone_regions": _parse_csv_list(
                    get("DEFAULT_PHONE_REGIONS", "US,GB,IN,AU,CA,SG,AE,DE,FR")
                ),
                "cost_fp": float(get("COST_FP", 1.0)),
                "cost_fn": float(get("COST_FN", 5.0)),
                "threshold_override": thr_val,
                "log_level": get("LOG_LEVEL", "INFO"),
                "log_json": _parse_bool(get("LOG_JSON"), True),
                "store_raw_history_default": _parse_bool(get("STORE_RAW_HISTORY_DEFAULT"), False),
                "enable_live_link_probe": _parse_bool(get("ENABLE_LIVE_LINK_PROBE"), False),
                "link_probe_timeout_sec": float(get("LINK_PROBE_TIMEOUT_SEC", 3.0)),
                "batch_upload_max_rows": int(get("BATCH_UPLOAD_MAX_ROWS", 500)),
                "batch_max_bytes": int(get("BATCH_MAX_BYTES", 1048576)),
                "campaign_jaccard_threshold": float(get("CAMPAIGN_JACCARD_THRESHOLD", 0.45)),
                "ocr_engine": get("OCR_ENGINE", "auto"),
                "llm_base_url": get("LLM_BASE_URL", "https://integrate.api.nvidia.com/v1"),
                "llm_api_key": get("LLM_API_KEY", "") or dotenv.get("NVIDIA_API_KEY", ""),
                "llm_model": get("LLM_MODEL", "nvidia/nemotron-3.5-super-vl-120b-a12b"),
                "llm_timeout_sec": float(get("LLM_TIMEOUT_SEC", 45.0)),
                "llm_enable_thinking": _parse_bool(get("LLM_ENABLE_THINKING"), False),
            }
            for dir_key in ("CONFIG_DIR", "DATA_DIR", "MODELS_DIR", "RESULTS_DIR"):
                val = get(dir_key)
                if val:
                    kwargs[dir_key.lower()] = Path(val).resolve()
            return cls(**kwargs)

        def model_post_init(self, __context: Any) -> None:
            self.project_root = Path(self.project_root).resolve()
            if self.config_dir is None:
                self.config_dir = self.project_root / "config"
            if self.data_dir is None:
                self.data_dir = self.project_root / "data"
            if self.models_dir is None:
                self.models_dir = self.project_root / "models"
            if self.results_dir is None:
                self.results_dir = self.project_root / "results"
            if not self.database_url:
                db_path = (self.data_dir / "app.db").as_posix()
                self.database_url = f"sqlite:///{db_path}"

        def resolve_secret_key(self) -> str:
            if self.secret_key and len(self.secret_key) >= 32:
                return self.secret_key
            if self.env.lower() == "prod":
                raise RuntimeError("IFG_SECRET_KEY (min 32 chars) must be configured when IFG_ENV=prod")
            if self.secret_key:
                return self.secret_key
            assert self.data_dir is not None
            key_file = self.data_dir / "secret.key"
            key_file.parent.mkdir(parents=True, exist_ok=True)
            if key_file.exists():
                val = key_file.read_text(encoding="utf-8").strip()
                if val:
                    return val
            val = secrets.token_hex(32)
            key_file.write_text(val, encoding="utf-8")
            try:
                os.chmod(key_file, 0o600)
            except OSError:
                pass
            return val

        def resolve_llm_api_key(self) -> str:
            return (self.llm_api_key or os.environ.get("NVIDIA_API_KEY", "")).strip()

        def llm_configured(self) -> bool:
            return bool(self.resolve_llm_api_key())


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    if _HAS_PYDANTIC_SETTINGS:
        return Settings()
    return Settings.from_env()  # type: ignore[attr-defined]


def reset_settings_cache() -> None:
    get_settings.cache_clear()


def load_yaml(path: Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return data or {}


@lru_cache(maxsize=1)
def get_model_config() -> dict[str, Any]:
    settings = get_settings()
    assert settings.config_dir is not None
    return load_yaml(settings.config_dir / "model.yaml")
