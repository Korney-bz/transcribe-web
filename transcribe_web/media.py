from __future__ import annotations

import logging
import os
import shlex
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from shutil import which
from urllib.parse import urlparse

from werkzeug.utils import secure_filename

from .time_utils import ffmpeg_time_str, ts_for_filename

YT_DOMAINS = (
    "youtube.com",
    "youtu.be",
    "tiktok.com",
    "vimeo.com",
    "vk.com",
    "rutube.ru",
    "instagram.com",
    "twitter.com",
    "x.com",
    "facebook.com",
)


_ffmpeg_bin_cache: str | None = None


def ffmpeg_binary() -> str:
    """Путь к ffmpeg: сначала PATH, затем бинарник из пакета imageio-ffmpeg (если установлен)."""
    global _ffmpeg_bin_cache
    if _ffmpeg_bin_cache:
        return _ffmpeg_bin_cache

    found = which("ffmpeg")
    if found:
        _ffmpeg_bin_cache = found
        return found

    try:
        import imageio_ffmpeg

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and Path(exe).exists():
            _ffmpeg_bin_cache = exe
            return exe
    except Exception:  # noqa: BLE001
        pass

    raise RuntimeError(
        "ffmpeg не найден. Установите ffmpeg в PATH или пакет imageio-ffmpeg "
        "(pip install imageio-ffmpeg)."
    )


def ensure_ffmpeg() -> None:
    ffmpeg_binary()


def is_url(s: str) -> bool:
    try:
        u = urlparse(s)
        return u.scheme in ("http", "https") and bool(u.netloc)
    except Exception:
        return False


def download_url(url: str, out_dir: Path) -> Path:
    host = urlparse(url).netloc.lower()
    out_dir.mkdir(parents=True, exist_ok=True)

    if any(d in host for d in YT_DOMAINS):
        try:
            import yt_dlp  # noqa: F401
        except ModuleNotFoundError:
            raise RuntimeError("Для загрузки по URL (YouTube/соцсети) установите yt-dlp: pip install yt-dlp")

        ydl_opts = {
            "outtmpl": str(out_dir / "%(title)s.%(ext)s"),
            "format": "bestaudio/bestvideo/best",
            "noplaylist": True,
            "quiet": True,
            "no_warnings": True,
        }

        with __import__("yt_dlp").YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=True)
            path = Path(ydl.prepare_filename(info))
            if not path.exists() and "ext" in info:
                path2 = path.with_suffix("." + info["ext"])
                if path2.exists():
                    path = path2
            if not path.exists():
                cand = sorted(out_dir.glob(f"*{info.get('id','')}*"), key=lambda p: p.stat().st_mtime, reverse=True)
                if cand:
                    path = cand[0]
            if not path.exists():
                raise FileNotFoundError("Не удалось определить путь скачанного файла через yt-dlp.")
            return path

    # Прямая ссылка: разрешаем только http/https, чтобы исключить file://, ftp://
    # и прочие схемы (защита от чтения локальных файлов / SSRF на сомнительные схемы).
    if not is_url(url):
        raise ValueError("Поддерживаются только ссылки http/https.")

    import urllib.request

    name = secure_filename(os.path.basename(urlparse(url).path)) or "downloaded_media"
    dest = out_dir / name
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as resp, open(dest, "wb") as fh:  # noqa: S310
        shutil.copyfileobj(resp, fh)
    if not dest.exists():
        raise FileNotFoundError("Не удалось скачать файл по прямой ссылке.")
    return dest


def make_snapshot_ffmpeg(input_path: Path, t: float, out_dir: Path, idx: int) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    base = input_path.stem
    ts_part = ts_for_filename(t)
    out_path = out_dir / f"{base}_{idx:03}_{ts_part}.png"
    cmd = [
        ffmpeg_binary(),
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(input_path),
        "-ss",
        ffmpeg_time_str(t),
        "-frames:v",
        "1",
        "-vf",
        "scale=iw:ih:flags=lanczos",
        "-y",
        str(out_path),
    ]
    logging.debug("Команда ffmpeg: %s", " ".join(shlex.quote(c) for c in cmd))
    subprocess.run(cmd, check=True)
    return out_path


@dataclass(frozen=True)
class CopiedFile:
    src: Path
    dst: Path


def copy_if_needed(src: Path, dst: Path) -> CopiedFile | None:
    try:
        if src.resolve() == dst.resolve():
            return None
        dst.write_bytes(src.read_bytes())
        return CopiedFile(src=src, dst=dst)
    except Exception:
        return None

