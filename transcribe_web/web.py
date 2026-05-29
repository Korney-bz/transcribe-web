from __future__ import annotations

import subprocess
import tempfile
import time
import zipfile
from pathlib import Path

from flask import (
    Flask,
    jsonify,
    render_template,
    request,
    send_file,
    send_from_directory,
)
from werkzeug.utils import secure_filename

from .asr import build_model, save_texts, transcribe_file
from .config import AppConfig
from .jobs import JobManager, JobProgress
from .llm import structure_text
from .media import copy_if_needed, download_url, ensure_ffmpeg, is_url, make_snapshot_ffmpeg
from .settings import Settings
from .time_utils import parse_srt_times_text, parse_times_block


def _form_int(form, name: str, default: int, *, lo: int | None = None, hi: int | None = None) -> int:
    raw = (form.get(name) or "").strip()
    if not raw:
        return default
    try:
        val = int(raw)
    except ValueError:
        return default
    if lo is not None:
        val = max(lo, val)
    if hi is not None:
        val = min(hi, val)
    return val


def _safe_unique_name(raw_name: str, fallback: str) -> str:
    """secure_filename + защита от пустого имени (например, кириллица целиком вырезается)."""
    name = secure_filename(raw_name)
    if not name or not Path(name).stem:
        ext = Path(raw_name).suffix or ""
        name = f"{fallback}{ext}"
    return name


def create_app(config: AppConfig) -> Flask:
    app = Flask(__name__, template_folder=str(config.app_root / "templates"))
    app.secret_key = config.secret_key
    app.config["MAX_CONTENT_LENGTH"] = config.max_content_length

    jobs = JobManager(max_concurrency=config.job_concurrency)
    settings = Settings(config)

    # Опциональная HTTP Basic Auth (включается, если заданы APP_AUTH_USER и APP_AUTH_PASSWORD).
    if config.auth_user and config.auth_password:
        import hmac

        @app.before_request
        def _require_auth():
            auth = request.authorization
            ok = (
                auth is not None
                and hmac.compare_digest(auth.username or "", config.auth_user)
                and hmac.compare_digest(auth.password or "", config.auth_password)
            )
            if not ok:
                from flask import Response

                return Response(
                    "Требуется авторизация", 401,
                    {"WWW-Authenticate": 'Basic realm="transcribe-web"'},
                )

    @app.errorhandler(413)
    def too_large(_e):
        limit_gb = config.max_content_length / (1024 ** 3)
        return jsonify(error=f"Файл слишком большой (лимит {limit_gb:.0f} ГБ)."), 413

    def _safe_under_root(rel: str) -> Path | None:
        """Абсолютный путь внутри текущей папки результатов или None (защита от traversal)."""
        root = settings.output_root()
        try:
            p = (root / rel).resolve()
        except Exception:  # noqa: BLE001
            return None
        if p != root and root not in p.parents:
            return None
        return p

    @app.route("/", methods=["GET"])
    def index():
        return render_template(
            "index.html",
            default_out=str(settings.output_root()),
            llm=settings.llm_public(),
            llm_configured=settings.llm().configured,
        )

    # ---- Настройки подключения LLM ----
    @app.route("/api/llm", methods=["GET"])
    def get_llm():
        return jsonify(settings.llm_public())

    @app.route("/api/llm", methods=["POST"])
    def set_llm():
        form = request.form if request.form else (request.get_json(silent=True) or {})
        base_url = form.get("base_url")
        model = form.get("model")
        api_key = form.get("api_key")
        clear_key = str(form.get("clear_key") or "").lower() in ("1", "true", "on", "yes")
        settings.set_llm(base_url=base_url, model=model, api_key=api_key, clear_key=clear_key)
        return jsonify(settings.llm_public())

    @app.route("/run", methods=["POST"])
    def run():
        try:
            ensure_ffmpeg()
        except Exception as e:  # noqa: BLE001
            return jsonify(error=str(e)), 400

        video_file = request.files.get("video_file")
        video_url = (request.form.get("video_url") or "").strip()
        keep_download = bool(request.form.get("keep_download"))

        # --- Папка результатов: можно задать в форме, запоминается как текущая ---
        requested_out = (request.form.get("out_dir") or "").strip()
        if requested_out:
            try:
                settings.set_output_dir(requested_out)
            except Exception as e:  # noqa: BLE001
                return jsonify(error=f"Не удалось использовать папку результатов: {e}"), 400
        out_root = settings.output_root()

        # --- Источник: либо файл, либо URL (читаем в потоке запроса) ---
        local_video_path: Path | None = None
        base_name: str | None = None
        download_from: str | None = None

        if video_file and video_file.filename:
            fname = _safe_unique_name(video_file.filename, f"upload_{int(time.time())}")
            local_video_path = config.upload_dir / fname
            video_file.save(local_video_path)
            base_name = Path(fname).stem
        elif video_url:
            if not is_url(video_url):
                return jsonify(error="URL должен начинаться с http:// или https://"), 400
            download_from = video_url
            base_name = "media"  # уточним после скачивания
        else:
            return jsonify(error="Нужно загрузить файл или указать URL."), 400

        do_transcribe = bool(request.form.get("do_transcribe"))
        do_shots = bool(request.form.get("do_shots"))
        if not do_transcribe and not do_shots:
            return jsonify(error="Выберите хотя бы одно действие: транскрибация или скриншоты."), 400

        # --- Параметры транскрибации ---
        model_name = request.form.get("model") or "large-v3"
        language = (request.form.get("language") or "ru").strip() or "ru"
        beam = _form_int(request.form, "beam", 5, lo=1, hi=10)
        min_sil_ms = _form_int(request.form, "min_silence_ms", 500, lo=100, hi=10000)
        use_vad = bool(request.form.get("use_vad"))
        prev_ctx = bool(request.form.get("prev_ctx"))
        word_ts = bool(request.form.get("word_ts"))
        prompt_text = (request.form.get("prompt") or "").strip() or None
        use_srt_from_transcribe = bool(request.form.get("use_srt_from_transcribe"))

        # --- Метки времени для скриншотов ---
        manual_times: list[float] = []
        try:
            manual_times = parse_times_block(request.form.get("times") or "")
        except Exception:  # noqa: BLE001
            return jsonify(error="Не удалось разобрать метки времени. Проверьте формат."), 400

        # SRT-файл (читаем в потоке запроса)
        uploaded_srt_times: list[float] = []
        srt_file = request.files.get("srt_file")
        if srt_file and srt_file.filename:
            if Path(srt_file.filename).suffix.lower() != ".srt":
                return jsonify(error="Загруженный файл SRT имеет неподдерживаемое расширение."), 400
            try:
                uploaded_srt_times = parse_srt_times_text(srt_file.read().decode("utf-8", errors="replace"))
            except Exception:  # noqa: BLE001
                return jsonify(error="Не удалось разобрать загруженный SRT-файл."), 400

        # ---- Рабочая функция (выполняется в фоне) ----
        def work(progress: JobProgress) -> dict:
            nonlocal local_video_path, base_name
            tmp_ctx: tempfile.TemporaryDirectory | None = None
            try:
                if download_from is not None:
                    progress.set(progress=2, stage="Скачивание источника")
                    if keep_download:
                        dl_dir = config.upload_dir
                    else:
                        tmp_ctx = tempfile.TemporaryDirectory()
                        dl_dir = Path(tmp_ctx.name)
                    local_video_path = download_url(
                        download_from, dl_dir, max_bytes=config.max_content_length
                    )
                    base_name = local_video_path.stem

                assert local_video_path is not None and base_name is not None
                job_id = f"{base_name}_{time.strftime('%Y%m%d_%H%M%S')}"
                job_dir = out_root / job_id
                job_dir.mkdir(parents=True, exist_ok=True)

                txt_path: Path | None = None
                srt_path: Path | None = None

                if do_transcribe:
                    progress.set(progress=5, stage="Загрузка модели")
                    model = build_model(model_name, device=config.device, compute_type=config.compute_type)

                    def on_progress(done_sec: float, total_sec: float) -> None:
                        if total_sec > 0:
                            pct = 5 + (done_sec / total_sec) * (85 if do_shots else 90)
                            progress.set(progress=pct, stage=f"Транскрибация {done_sec:.0f}/{total_sec:.0f}с")
                        else:
                            progress.set(stage=f"Транскрибация {done_sec:.0f}с")

                    progress.set(progress=5, stage="Транскрибация")
                    plain_text, srt_text = transcribe_file(
                        model=model,
                        input_path=local_video_path,
                        language=language,
                        initial_prompt=prompt_text,
                        beam_size=beam,
                        vad_filter=use_vad,
                        min_silence_ms=min_sil_ms,
                        condition_on_previous_text=prev_ctx,
                        word_timestamps=word_ts,
                        progress_cb=on_progress,
                    )
                    base_out = job_dir / base_name
                    txt_path, srt_path = save_texts(base_out, plain_text, srt_text)
                    progress.flash("Транскрибация завершена.", "ok")

                files: list[dict] = []
                if do_shots:
                    progress.set(progress=90, stage="Скриншоты")
                    times: list[float] = list(manual_times) + list(uploaded_srt_times)
                    if use_srt_from_transcribe and srt_path is not None and srt_path.exists():
                        times += parse_srt_times_text(srt_path.read_text(encoding="utf-8"))
                    times = sorted(set(round(t, 3) for t in times))

                    if not times:
                        progress.flash(
                            "Для скриншотов нет меток времени (укажите вручную, загрузите SRT "
                            "или возьмите из транскрипции).",
                            "err",
                        )
                    else:
                        if download_from is not None and keep_download:
                            copy_if_needed(local_video_path, job_dir / local_video_path.name)

                        total = len(times)
                        for i, t in enumerate(times, start=1):
                            progress.set(progress=90 + (i / total) * 10, stage=f"Скриншот {i}/{total}")
                            try:
                                shot = make_snapshot_ffmpeg(local_video_path, t, job_dir, i)
                                files.append({"name": shot.name, "web": shot.relative_to(out_root).as_posix()})
                            except subprocess.CalledProcessError as e:
                                progress.flash(f"ffmpeg ошибка на t={t:.3f}: {e}", "err")
                            except Exception as e:  # noqa: BLE001
                                progress.flash(f"Ошибка на t={t:.3f}: {e}", "err")
                        progress.flash(f"Скриншоты готовы: {len(files)} файл(ов).", "ok")

                return {
                    "folder": str(job_dir),
                    "job": job_dir.relative_to(out_root).as_posix(),
                    "files": files,
                    "txt_web": (txt_path.relative_to(out_root).as_posix() if txt_path else None),
                    "srt_web": (srt_path.relative_to(out_root).as_posix() if srt_path else None),
                }
            finally:
                if tmp_ctx is not None:
                    tmp_ctx.cleanup()

        job_id = jobs.submit(work)
        return jsonify(job_id=job_id)

    @app.route("/status/<job_id>")
    def status(job_id: str):
        job = jobs.get(job_id)
        if job is None:
            return jsonify(error="Задача не найдена"), 404
        return jsonify(job.to_dict())

    @app.route("/structure", methods=["POST"])
    def structure():
        llm_cfg = settings.llm()
        if not llm_cfg.configured:
            return jsonify(error="ИИ-агент не настроен: укажите API-ключ в настройках подключения."), 400

        rel = request.form.get("txt")
        if rel is None and request.is_json:
            rel = (request.get_json(silent=True) or {}).get("txt")
        rel = (rel or "").strip()
        if not rel:
            return jsonify(error="Не указан файл расшифровки."), 400

        txt_path = _safe_under_root(rel)
        if txt_path is None or not txt_path.exists() or txt_path.suffix.lower() != ".txt":
            return jsonify(error="Файл расшифровки не найден."), 404

        try:
            raw_text = txt_path.read_text(encoding="utf-8")
        except Exception:  # noqa: BLE001
            return jsonify(error="Не удалось прочитать файл расшифровки."), 500

        out_root = settings.output_root()
        md_path = txt_path.with_name(txt_path.stem + "_structured.md")

        def work(progress: JobProgress) -> dict:
            progress.set(progress=3, stage="Подготовка текста")

            def on_progress(done: int, total: int) -> None:
                pct = 3 + (done / max(total, 1)) * 94
                progress.set(progress=pct, stage=f"Структуризация: часть {min(done + 1, total)}/{total}")

            md = structure_text(llm_cfg, raw_text, progress_cb=on_progress)
            md_path.write_text(md, encoding="utf-8")
            progress.flash("Структуризация завершена.", "ok")
            return {
                "md_web": md_path.relative_to(out_root).as_posix(),
                "md_text": md,
            }

        job_id = jobs.submit(work)
        return jsonify(job_id=job_id)

    @app.route("/history")
    def history():
        items = []
        root = settings.output_root()
        for p in sorted(root.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True):
            if p.is_dir():
                items.append(
                    {
                        "job": p.name,
                        "mtime": int(p.stat().st_mtime),
                        "count": sum(1 for _ in p.iterdir()),
                    }
                )
        return jsonify(items=items[:50], root=str(root))

    @app.route("/results/<path:subpath>")
    def serve_result(subpath: str):
        return send_from_directory(settings.output_root(), subpath, as_attachment=False)

    @app.route("/download/<path:job>")
    def download_zip(job: str):
        root = settings.output_root()
        folder = (root / job).resolve()
        if root not in folder.parents and folder != root:
            return "Некорректный путь", 400
        if not folder.exists() or not folder.is_dir():
            return "Папка не найдена", 404

        zip_path = folder.with_suffix(".zip")
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
            for p in folder.rglob("*"):
                if p.is_file():
                    zf.write(p, arcname=p.relative_to(folder))
        return send_file(zip_path, as_attachment=True, download_name=zip_path.name)

    return app
