from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Callable

from .time_utils import srt_timestamp, text_timestamp

# Кеш загруженных моделей: модель large-v3 весит несколько ГБ и инициализируется
# секунды/минуты, поэтому грузим её один раз на (имя, device, compute_type).
_model_cache: dict[tuple[str, str, str], object] = {}
_model_lock = threading.Lock()


def _resolve_device(device: str | None) -> str:
    if device:
        return device
    try:
        import torch  # noqa: F401
        import torch.cuda  # noqa: F401

        return "cuda" if getattr(torch.cuda, "is_available", lambda: False)() else "cpu"
    except Exception:
        return "cpu"


def build_model(model_name: str, device: str | None = None, compute_type: str | None = None):
    """Возвращает модель из кеша или загружает её один раз (потокобезопасно)."""
    from faster_whisper import WhisperModel

    device = _resolve_device(device)
    if compute_type is None:
        compute_type = "float16" if device == "cuda" else "int8"

    key = (model_name, device, compute_type)
    cached = _model_cache.get(key)
    if cached is not None:
        return cached

    with _model_lock:
        cached = _model_cache.get(key)
        if cached is not None:
            return cached
        logging.info("Загрузка модели: %s | device=%s | compute_type=%s", model_name, device, compute_type)
        model = WhisperModel(model_name, device=device, compute_type=compute_type)
        _model_cache[key] = model
        return model


def transcribe_file(
    model,
    input_path: Path,
    *,
    language: str = "ru",
    initial_prompt: str | None = None,
    beam_size: int = 5,
    vad_filter: bool = True,
    min_silence_ms: int = 500,
    condition_on_previous_text: bool = False,
    word_timestamps: bool = True,
    progress_cb: Callable[[float, float], None] | None = None,
) -> tuple[str, str]:
    """
    Возвращает (plain_text_with_segment_timecodes, srt_text).

    progress_cb(processed_sec, total_sec) вызывается по мере обработки сегментов
    (total_sec — длительность медиа из info; 0.0, если неизвестна).
    """
    segments, info = model.transcribe(
        str(input_path),
        language=language,
        initial_prompt=initial_prompt,
        beam_size=beam_size,
        vad_filter=vad_filter,
        vad_parameters=dict(min_silence_duration_ms=min_silence_ms),
        condition_on_previous_text=condition_on_previous_text,
        word_timestamps=word_timestamps,
    )

    total_sec = float(getattr(info, "duration", 0.0) or 0.0)

    txt_lines: list[str] = []
    srt_lines: list[str] = []
    idx = 1

    for seg in segments:
        seg_text = (getattr(seg, "text", "") or "").strip()
        if progress_cb is not None:
            progress_cb(float(getattr(seg, "end", 0.0) or 0.0), total_sec)
        if not seg_text:
            continue

        start_ts = text_timestamp(getattr(seg, "start", 0.0) or 0.0)
        end_ts = text_timestamp(getattr(seg, "end", 0.0) or 0.0)
        txt_lines.append(f"[{start_ts}–{end_ts}] {seg_text}")

        srt_lines += [
            str(idx),
            f"{srt_timestamp(seg.start)} --> {srt_timestamp(seg.end)}",
            seg_text,
            "",
        ]
        idx += 1

    if progress_cb is not None and total_sec:
        progress_cb(total_sec, total_sec)

    plain_text = "\n".join(txt_lines).strip()
    srt_text = "\n".join(srt_lines)
    return plain_text, srt_text


def save_texts(out_base: Path, plain_text: str, srt_text: str) -> tuple[Path, Path]:
    out_base.parent.mkdir(parents=True, exist_ok=True)
    txt = out_base.with_suffix(".txt")
    srt = out_base.with_suffix(".srt")
    txt.write_text(plain_text, encoding="utf-8")
    srt.write_text(srt_text, encoding="utf-8")
    return txt, srt
