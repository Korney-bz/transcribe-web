from __future__ import annotations

import logging
import os
import secrets
from dataclasses import dataclass
from pathlib import Path

# Размер по умолчанию для лимита загрузки (ГБ -> байты).
_DEFAULT_MAX_UPLOAD_GB = 5


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        logging.warning("Переменная %s=%r не является числом, использую %s", name, raw, default)
        return default


@dataclass(frozen=True)
class LLMConfig:
    base_url: str
    api_key: str
    model: str
    max_tokens: int
    temperature: float
    chunk_chars: int
    timeout: int
    # Имя параметра лимита токенов (max_tokens / max_completion_tokens для o-серии).
    token_param: str = "max_tokens"
    # Отправлять ли temperature (некоторые модели её не принимают).
    send_temperature: bool = True

    @property
    def configured(self) -> bool:
        return bool(self.api_key)


@dataclass(frozen=True)
class AppConfig:
    app_root: Path
    upload_dir: Path
    output_root: Path  # базовый корень для результатов (фиксирован, не меняется из UI)
    secret_key: str
    max_content_length: int
    # Параметры модели транскрибации (можно переопределить через окружение).
    device: str | None
    compute_type: str | None
    llm: LLMConfig
    # Опциональная HTTP Basic Auth (включается, если заданы оба значения).
    auth_user: str | None
    auth_password: str | None
    # Максимум одновременно выполняемых фоновых задач.
    job_concurrency: int

    @staticmethod
    def from_env(app_root: Path) -> "AppConfig":
        upload_dir = app_root / "uploads"
        # Базовый корень результатов: по умолчанию results/ в проекте, можно сменить через OUTPUT_DIR.
        out_env = os.environ.get("OUTPUT_DIR")
        output_root = Path(out_env).expanduser().resolve() if out_env else (app_root / "results")
        upload_dir.mkdir(parents=True, exist_ok=True)
        output_root.mkdir(parents=True, exist_ok=True)

        secret_key = os.environ.get("FLASK_SECRET_KEY")
        if not secret_key:
            # Без фиксированного дефолта: генерируем эфемерный ключ и предупреждаем.
            secret_key = secrets.token_hex(32)
            logging.warning(
                "FLASK_SECRET_KEY не задан — сгенерирован временный ключ. "
                "Сессии будут сбрасываться при перезапуске; задайте FLASK_SECRET_KEY в эксплуатации."
            )

        max_gb = _env_int("MAX_UPLOAD_GB", _DEFAULT_MAX_UPLOAD_GB)
        max_content_length = max_gb * 1024 * 1024 * 1024

        device = os.environ.get("ASR_DEVICE") or None
        compute_type = os.environ.get("ASR_COMPUTE_TYPE") or None

        temp_raw = os.environ.get("LLM_TEMPERATURE")
        llm = LLMConfig(
            base_url=(os.environ.get("LLM_BASE_URL") or "https://api.openai.com/v1").rstrip("/"),
            api_key=os.environ.get("LLM_API_KEY", ""),
            model=os.environ.get("LLM_MODEL") or "gpt-4o-mini",
            max_tokens=_env_int("LLM_MAX_TOKENS", 8000),
            temperature=float(temp_raw) if temp_raw else 0.2,
            # ~символов исходного текста на один запрос (консервативно для разных моделей).
            chunk_chars=_env_int("LLM_CHUNK_CHARS", 12000),
            timeout=_env_int("LLM_TIMEOUT", 180),
            token_param=os.environ.get("LLM_TOKEN_PARAM") or "max_tokens",
            # LLM_TEMPERATURE="" (пустая строка) → не отправлять temperature.
            send_temperature=temp_raw != "",
        )

        auth_user = os.environ.get("APP_AUTH_USER") or None
        auth_password = os.environ.get("APP_AUTH_PASSWORD") or None

        return AppConfig(
            app_root=app_root,
            upload_dir=upload_dir,
            output_root=output_root,
            secret_key=secret_key,
            max_content_length=max_content_length,
            device=device,
            compute_type=compute_type,
            llm=llm,
            auth_user=auth_user,
            auth_password=auth_password,
            job_concurrency=max(1, _env_int("JOB_CONCURRENCY", 2)),
        )
