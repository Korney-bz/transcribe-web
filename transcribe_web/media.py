from __future__ import annotations

import ipaddress
import logging
import os
import shlex
import shutil
import socket
import subprocess
import urllib.request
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


def _host_is_public(host: str) -> bool:
    """True, если ВСЕ резолвящиеся адреса хоста публичные (защита от SSRF)."""
    if not host:
        return False
    try:
        infos = socket.getaddrinfo(host, None)
    except OSError:
        return False
    for info in infos:
        ip = info[4][0]
        try:
            addr = ipaddress.ip_address(ip)
        except ValueError:
            return False
        if (addr.is_private or addr.is_loopback or addr.is_link_local
                or addr.is_reserved or addr.is_multicast or addr.is_unspecified):
            return False
    return True


def ensure_public_url(url: str) -> None:
    """Проверяет, что URL http/https и ведёт на публичный адрес (не localhost/внутренняя сеть)."""
    if not is_url(url):
        raise ValueError("Поддерживаются только ссылки http/https.")
    host = urlparse(url).hostname or ""
    if not _host_is_public(host):
        raise ValueError(f"Запрещён доступ к непубличному адресу: {host or url}")


class _PublicOnlyRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Проверяет, что цель редиректа тоже ведёт на публичный адрес."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        ensure_public_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def is_url(s: str) -> bool:
    try:
        u = urlparse(s)
        return u.scheme in ("http", "https") and bool(u.netloc)
    except Exception:
        return False


def download_url(url: str, out_dir: Path, *, max_bytes: int | None = None) -> Path:
    # SSRF-защита: запрещаем непубличные адреса (localhost, внутренняя сеть, метаданные облака).
    ensure_public_url(url)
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

    # Прямая ссылка. Схема и публичность хоста уже проверены ensure_public_url выше;
    # дополнительно валидируем каждый редирект (_PublicOnlyRedirectHandler) и ограничиваем размер.
    name = secure_filename(os.path.basename(urlparse(url).path)) or "downloaded_media"
    dest = out_dir / name
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    opener = urllib.request.build_opener(_PublicOnlyRedirectHandler())
    written = 0
    with opener.open(req, timeout=60) as resp, open(dest, "wb") as fh:  # noqa: S310
        while True:
            chunk = resp.read(1024 * 256)
            if not chunk:
                break
            written += len(chunk)
            if max_bytes is not None and written > max_bytes:
                fh.close()
                dest.unlink(missing_ok=True)
                raise ValueError("Файл по ссылке превышает допустимый размер.")
            fh.write(chunk)
    if not dest.exists():
        raise FileNotFoundError("Не удалось скачать файл по прямой ссылке.")
    return dest


def make_snapshot_ffmpeg(input_path: Path, t: float, out_dir: Path, idx: int) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    base = input_path.stem
    ts_part = ts_for_filename(t)
    out_path = out_dir / f"{base}_{idx:03}_{ts_part}.png"
    # -ss ПЕРЕД -i — быстрый seek по ключевым кадрам (без декодирования с начала файла).
    # Критично для длинных видео и множества меток времени.
    cmd = [
        ffmpeg_binary(),
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        ffmpeg_time_str(t),
        "-i",
        str(input_path),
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

