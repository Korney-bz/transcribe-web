from __future__ import annotations

import json
import logging
import urllib.error
import urllib.request
from typing import Callable

from .config import LLMConfig

SYSTEM_PROMPT = (
    "Ты — ассистент, который структурирует сырые расшифровки (транскрипции) встреч, "
    "совещаний и видео, в том числе по тематике 1С и бизнес-процессов.\n"
    "Задача: превратить сырой транскрибированный текст в аккуратно структурированный "
    "документ в формате Markdown.\n\n"
    "Жёсткие правила:\n"
    "- Сохрани ВСЁ содержание и контекст. Ничего не удаляй и не сокращай по смыслу.\n"
    "- Не выдумывай факты, имена, цифры и термины, которых нет в тексте.\n"
    "- Раздели текст на логические разделы с заголовками (## и ###) по темам обсуждения.\n"
    "- Где уместно — используй списки для перечислений, шагов, пунктов.\n"
    "- Можно убирать слова-паразиты, оговорки и повторы, чинить пунктуацию и явные ошибки "
    "распознавания, но смысл и формулировки говорящих сохраняй.\n"
    "- Не добавляй от себя резюме, выводы, оценки или комментарии — только структурированный "
    "исходный текст.\n"
    "- Ответ — только итоговый Markdown, без пояснений и без обрамляющих ``` блоков."
)


class LLMError(RuntimeError):
    pass


def _chat(config: LLMConfig, messages: list[dict]) -> str:
    if not config.configured:
        raise LLMError(
            "LLM не настроен: задайте переменную окружения LLM_API_KEY "
            "(и при необходимости LLM_BASE_URL, LLM_MODEL)."
        )

    url = f"{config.base_url}/chat/completions"
    payload = {
        "model": config.model,
        "messages": messages,
        config.token_param: config.max_tokens,
    }
    if config.send_temperature:
        payload["temperature"] = config.temperature
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={
            "Authorization": f"Bearer {config.api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=config.timeout) as resp:  # noqa: S310
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        detail = ""
        try:
            detail = e.read().decode("utf-8", errors="replace")[:500]
        except Exception:  # noqa: BLE001
            pass
        raise LLMError(f"Ошибка LLM API {e.code}: {detail or e.reason}") from e
    except urllib.error.URLError as e:
        raise LLMError(f"Не удалось соединиться с LLM API: {e.reason}") from e

    try:
        return body["choices"][0]["message"]["content"].strip()
    except (KeyError, IndexError, TypeError) as e:
        raise LLMError(f"Неожиданный ответ LLM API: {str(body)[:300]}") from e


def _split_by_lines(text: str, chunk_chars: int) -> list[str]:
    """Режет текст на части по границам строк (сегментов), не разрывая строки."""
    lines = text.splitlines()
    chunks: list[str] = []
    cur: list[str] = []
    cur_len = 0
    for line in lines:
        add = len(line) + 1
        if cur and cur_len + add > chunk_chars:
            chunks.append("\n".join(cur))
            cur, cur_len = [], 0
        cur.append(line)
        cur_len += add
    if cur:
        chunks.append("\n".join(cur))
    return chunks or [text]


def structure_text(
    config: LLMConfig,
    raw_text: str,
    *,
    progress_cb: Callable[[int, int], None] | None = None,
) -> str:
    """
    Структурирует расшифровку в Markdown, сохраняя всё содержание.
    Длинный текст обрабатывается частями с передачей хвоста контекста.
    """
    raw_text = (raw_text or "").strip()
    if not raw_text:
        raise LLMError("Пустой текст для структуризации.")

    chunks = _split_by_lines(raw_text, config.chunk_chars)
    total = len(chunks)
    logging.info("Структуризация: %d символов, %d частей", len(raw_text), total)

    results: list[str] = []
    for i, chunk in enumerate(chunks):
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        if i > 0:
            tail = chunks[i - 1][-700:]
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "Это ПРОДОЛЖЕНИЕ той же расшифровки. Предыдущий фрагмент закончился так "
                        f"(для контекста, НЕ повторяй его):\n---\n{tail}\n---\n"
                        "Продолжи структурирование, сохраняя единую иерархию заголовков."
                    ),
                }
            )
        messages.append(
            {
                "role": "user",
                "content": f"Структурируй этот фрагмент расшифровки:\n\n{chunk}",
            }
        )
        if progress_cb is not None:
            progress_cb(i, total)
        results.append(_chat(config, messages))

    if progress_cb is not None:
        progress_cb(total, total)

    return "\n\n".join(results).strip()
