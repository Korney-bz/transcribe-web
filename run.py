from __future__ import annotations

import logging
import os
from pathlib import Path

# чтобы не ругались MKL/OpenMP на некоторых системах
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from transcribe_web.config import AppConfig
from transcribe_web.web import create_app


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

    app_root = Path(__file__).resolve().parent
    config = AppConfig.from_env(app_root)
    app = create_app(config)

    # debug по умолчанию выключен (интерактивный отладчик Werkzeug = RCE при доступе по сети).
    # Включить только для локальной разработки: FLASK_DEBUG=1
    debug = os.environ.get("FLASK_DEBUG", "0").lower() in ("1", "true", "yes")
    host = os.environ.get("FLASK_HOST", "127.0.0.1")
    port = int(os.environ.get("FLASK_PORT", "5055"))
    # threaded=True — чтобы опрос /status работал во время фоновой задачи.
    app.run(host=host, port=port, debug=debug, threaded=True)


if __name__ == "__main__":
    main()

