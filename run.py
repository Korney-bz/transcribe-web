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

    if debug:
        # threaded=True — чтобы опрос /status работал во время фоновой задачи.
        app.run(host=host, port=port, debug=True, threaded=True)
        return

    # Прод: предпочитаем waitress (нормальный WSGI-сервер). Если не установлен — предупреждаем.
    try:
        from waitress import serve
    except ImportError:
        logging.warning(
            "waitress не установлен — запускаю встроенный сервер Flask (не для продакшена). "
            "Установите: pip install waitress"
        )
        app.run(host=host, port=port, debug=False, threaded=True)
        return

    threads = int(os.environ.get("WAITRESS_THREADS", "8"))
    logging.info("Запуск через waitress на http://%s:%s (threads=%s)", host, port, threads)
    serve(app, host=host, port=port, threads=threads)


if __name__ == "__main__":
    main()

