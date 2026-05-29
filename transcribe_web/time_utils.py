from __future__ import annotations

import math
import re


def srt_timestamp(t: float) -> str:
    if t < 0:
        t = 0.0
    hh = int(t // 3600)
    mm = int((t % 3600) // 60)
    ss = int(t % 60)
    ms = int(round((t - math.floor(t)) * 1000))
    return f"{hh:02}:{mm:02}:{ss:02},{ms:03}"


def text_timestamp(t: float) -> str:
    if t is None or t < 0:
        t = 0.0
    hh = int(t // 3600)
    mm = int((t % 3600) // 60)
    ss = int(t % 60)
    ms = int(round((t - math.floor(t)) * 1000))
    return (f"{hh:02}:{mm:02}:{ss:02}.{ms:03}") if hh > 0 else (f"{mm:02}:{ss:02}.{ms:03}")


def ffmpeg_time_str(t: float) -> str:
    return text_timestamp(t)


def ts_for_filename(t: float) -> str:
    hh = int(t // 3600)
    mm = int((t % 3600) // 60)
    ss = int(t % 60)
    ms = int(round((t - math.floor(t)) * 1000))
    return f"{hh:02}h_{mm:02}m_{ss:02}.{ms:03}s"


def parse_time(s: str) -> float:
    """
    Поддержка: HH:MM:SS(.mmm) / MM:SS(.mmm) / SS(.mmm) / 1h2m3.45s / 2m30s / 90.5 / 90,5
    """
    s = s.strip().lower()
    if not s:
        raise ValueError("Пустая метка времени.")

    if any(ch in s for ch in "hms"):
        pattern = r"(?:(?P<h>\d+(?:\.\d+)?)h)?(?:(?P<m>\d+(?:\.\d+)?)m)?(?:(?P<s>\d+(?:\.\d+)?)s?)?"
        m = re.fullmatch(pattern, s)
        if not m:
            raise ValueError(f"Неверный формат метки времени: {s}")
        h = float(m.group("h") or 0)
        m_ = float(m.group("m") or 0)
        sec = float(m.group("s") or 0)
        return h * 3600 + m_ * 60 + sec

    if ":" in s:
        parts = s.replace(",", ".").split(":")
        if len(parts) == 3:
            hh, mm, ss = parts
            return int(hh) * 3600 + int(mm) * 60 + float(ss)
        if len(parts) == 2:
            mm, ss = parts
            return int(mm) * 60 + float(ss)
        raise ValueError(f"Неверный формат метки времени: {s}")

    return float(s.replace(",", "."))


def parse_times_block(text: str) -> list[float]:
    times: list[float] = []
    for raw in re.split(r"[,\n;]+", text or ""):
        chunk = raw.strip()
        if not chunk:
            continue
        times.append(parse_time(chunk))
    return sorted(set(round(t, 3) for t in times))


def parse_srt_times_text(srt_text: str) -> list[float]:
    times: list[float] = []
    line_re = re.compile(r"(?P<s>\d{2}:\d{2}:\d{2},\d{3})\s*-->\s*(?P<e>\d{2}:\d{2}:\d{2},\d{3})")

    def to_sec(ts: str) -> float:
        ts = ts.replace(",", ".")
        hh, mm, rest = ts.split(":")
        ss, ms = rest.split(".")
        return int(hh) * 3600 + int(mm) * 60 + int(ss) + int(ms) / 1000.0

    for line in (srt_text or "").splitlines():
        m = line_re.search(line)
        if m:
            times.append(round(to_sec(m.group("s")), 3))
    return sorted(set(times))

