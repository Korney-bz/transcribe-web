from __future__ import annotations

import json
import logging
import threading
from pathlib import Path

from .config import AppConfig, LLMConfig

# Файл хранит ИЗМЕНЯЕМЫЕ через UI настройки (папка результатов, подключение LLM).
# Содержит api_key в открытом виде → добавлен в .gitignore, наружу не отдаётся.
SETTINGS_FILENAME = "app_settings.json"


class Settings:
    """Runtime-настройки поверх значений из окружения (AppConfig). Сохраняются в JSON."""

    def __init__(self, config: AppConfig) -> None:
        self._config = config
        self._lock = threading.Lock()
        self._file = config.app_root / SETTINGS_FILENAME
        self._data = self._load()

    @property
    def base_root(self) -> Path:
        return self._config.output_root

    def _defaults(self) -> dict:
        return {
            # Подпапка ОТНОСИТЕЛЬНО базового корня (output_root). "" = сам корень.
            "output_subdir": "",
            "llm": {
                "base_url": self._config.llm.base_url,
                "model": self._config.llm.model,
                "api_key": self._config.llm.api_key,
            },
        }

    def _load(self) -> dict:
        data = self._defaults()
        if self._file.exists():
            try:
                disk = json.loads(self._file.read_text(encoding="utf-8"))
                if disk.get("output_subdir") is not None:
                    data["output_subdir"] = str(disk["output_subdir"])
                llm = disk.get("llm") or {}
                for k in ("base_url", "model", "api_key"):
                    if llm.get(k):
                        data["llm"][k] = llm[k]
            except Exception:  # noqa: BLE001
                logging.warning("Не удалось прочитать %s, использую значения по умолчанию", self._file)
        return data

    def _save(self) -> None:
        try:
            self._file.write_text(
                json.dumps(self._data, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        except Exception:  # noqa: BLE001
            logging.exception("Не удалось сохранить настройки в %s", self._file)

    # ---- Папка результатов (всегда внутри базового корня) ----
    def _resolve_subdir(self, subdir: str) -> Path:
        """Возвращает путь base/subdir, гарантированно внутри base (иначе ValueError)."""
        base = self.base_root.resolve()
        sub = (subdir or "").strip().strip("/\\")
        if not sub:
            return base
        p = (base / sub).resolve()
        if p != base and base not in p.parents:
            raise ValueError("Папка результатов должна быть внутри базового корня.")
        return p

    def output_root(self) -> Path:
        with self._lock:
            sub = self._data["output_subdir"]
        try:
            p = self._resolve_subdir(sub)
        except ValueError:
            p = self.base_root.resolve()
        p.mkdir(parents=True, exist_ok=True)
        return p

    def set_output_dir(self, path: str) -> Path:
        """Принимает подпапку (относительную) или абсолютный путь ВНУТРИ базового корня."""
        raw = (path or "").strip()
        base = self.base_root.resolve()
        candidate = Path(raw).expanduser()
        # Абсолютный путь приводим к относительному относительно базы.
        if candidate.is_absolute():
            cand_res = candidate.resolve()
            if cand_res != base and base not in cand_res.parents:
                raise ValueError(
                    f"Папка должна быть внутри {base}. Укажите имя подпапки, например «встречи/2026»."
                )
            sub = "" if cand_res == base else cand_res.relative_to(base).as_posix()
        else:
            sub = raw.strip("/\\")

        p = self._resolve_subdir(sub)  # повторная валидация
        p.mkdir(parents=True, exist_ok=True)
        with self._lock:
            self._data["output_subdir"] = sub
            self._save()
        return p

    # ---- LLM ----
    def llm(self) -> LLMConfig:
        base = self._config.llm
        with self._lock:
            d = dict(self._data["llm"])
        return LLMConfig(
            base_url=d["base_url"].rstrip("/"),
            api_key=d["api_key"],
            model=d["model"],
            max_tokens=base.max_tokens,
            temperature=base.temperature,
            chunk_chars=base.chunk_chars,
            timeout=base.timeout,
        )

    def set_llm(self, *, base_url: str | None = None, model: str | None = None,
                api_key: str | None = None, clear_key: bool = False) -> None:
        with self._lock:
            if base_url is not None and base_url.strip():
                self._data["llm"]["base_url"] = base_url.strip()
            if model is not None and model.strip():
                self._data["llm"]["model"] = model.strip()
            if clear_key:
                self._data["llm"]["api_key"] = ""
            elif api_key is not None and api_key.strip():
                self._data["llm"]["api_key"] = api_key.strip()
            self._save()

    def llm_public(self) -> dict:
        """Публичные данные о подключении LLM — БЕЗ ключа."""
        with self._lock:
            d = self._data["llm"]
            return {
                "base_url": d["base_url"],
                "model": d["model"],
                "has_key": bool(d["api_key"]),
            }
