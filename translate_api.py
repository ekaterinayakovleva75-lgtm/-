"""Перевод китайского текста на русский моделью NLLB-200 (distilled, 600M): translate(text) -> dict.

Проверка входа такая же, как в stub.py / model_api.py (контракт API): те же ApiError и коды
empty_text, text_too_long, not_chinese; сбой модели -> internal_error (500).

Первый запуск скачивает модель (около 2,5 ГБ) в кэш Hugging Face; потом работает без интернета.
Всё считается на процессоре. Настройки через переменные окружения:
  NLLB_MODEL     — имя модели (по умолчанию facebook/nllb-200-distilled-600M)
  NLLB_BEAMS     — ширина луча при генерации: 1 = быстрее, 2–4 = качественнее, но медленнее
  NLLB_QUANTIZE  — 1: сжать веса до int8 (быстрее на процессоре, возможна небольшая потеря качества)
  NLLB_PRELOAD   — 0: не загружать модель при старте сервера (main.py)
Лицензия модели NLLB-200: CC-BY-NC 4.0 (только некоммерческое использование).
"""
import os
import re
import threading

from stub import MAX_LEN, MIN_CJK_SHARE, ApiError

MODEL_NAME = os.environ.get("NLLB_MODEL", "facebook/nllb-200-distilled-600M")
SRC_LANG, TGT_LANG = "zho_Hans", "rus_Cyrl"       # упрощённые иероглифы -> русский
MODEL_VERSION = "nllb-600m-0.1"
NUM_BEAMS = int(os.environ.get("NLLB_BEAMS", "1"))
QUANTIZE = os.environ.get("NLLB_QUANTIZE", "0") == "1"
CHUNK_CHARS = 120      # максимум символов в одном фрагменте: NLLB лучше переводит короткие куски
BATCH = 8              # сколько фрагментов переводится за один проход

_load_lock = threading.Lock()
_run_lock = threading.Lock()     # на процессоре переводим по одному запросу за раз
_tok = None
_model = None
_tgt_id = None

_SENT_END = re.compile(r"(?<=[。！？；!?;…])")
_COMMA = re.compile(r"(?<=[，、,：:])")
_SPACE_BETWEEN_CJK = re.compile(r"(?<=[一-鿿，。！？；：、”’）》])\s+(?=[一-鿿“‘（《])")


def _is_cjk(ch: str) -> bool:
    return "一" <= ch <= "鿿"


def _load():
    """Ленивая загрузка модели при первом обращении (потокобезопасно)."""
    global _tok, _model, _tgt_id
    if _model is None:
        with _load_lock:
            if _model is None:
                from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

                tok = AutoTokenizer.from_pretrained(MODEL_NAME, src_lang=SRC_LANG)
                model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME).eval()
                if QUANTIZE:
                    import torch
                    try:
                        from torch.ao.quantization import quantize_dynamic
                    except ImportError:
                        from torch.quantization import quantize_dynamic
                    model = quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
                _tgt_id = tok.convert_tokens_to_ids(TGT_LANG)
                _tok = tok
                _model = model          # присваивается последним: по нему проверяется готовность


def preload():
    """Загрузка модели заранее (вызывается при старте сервера в отдельном потоке)."""
    try:
        _load()
        print("NLLB загружена.")
    except Exception as exc:  # noqa: BLE001 — сервер должен работать и без перевода
        print("NLLB не загружена:", exc)


def _pieces(line: str, limit: int = CHUNK_CHARS) -> list:
    """Режет одну строку на фрагменты не длиннее limit: по предложениям, затем по запятым, затем по длине."""
    pieces = []
    for sent in (s for s in _SENT_END.split(line) if s.strip()):
        if len(sent) <= limit:
            pieces.append(sent)
            continue
        cur = ""
        for part in (p for p in _COMMA.split(sent) if p.strip()):
            if len(part) > limit:                       # длинный кусок без запятых
                if cur:
                    pieces.append(cur)
                    cur = ""
                pieces.extend(part[i:i + limit] for i in range(0, len(part), limit))
            elif len(cur) + len(part) <= limit:
                cur += part
            else:
                pieces.append(cur)
                cur = part
        if cur:
            pieces.append(cur)
    merged = []                                         # склеиваем короткие соседние предложения
    for p in pieces:
        if merged and len(merged[-1]) + len(p) <= limit:
            merged[-1] += p
        else:
            merged.append(p)
    return merged


def split_text(text: str) -> list:
    """Список строк текста; каждая строка — список фрагментов для перевода."""
    lines = []
    for raw in text.splitlines():
        line = _SPACE_BETWEEN_CJK.sub("", raw.strip())
        if line:
            lines.append(_pieces(line))
    return lines


def _translate_chunks(chunks: list) -> list:
    import torch

    _load()
    order = sorted(range(len(chunks)), key=lambda i: len(chunks[i]))   # похожие по длине — в один пакет
    out = [""] * len(chunks)
    with _run_lock, torch.inference_mode():
        for s in range(0, len(order), BATCH):
            idx = order[s:s + BATCH]
            enc = _tok([chunks[i] for i in idx], return_tensors="pt", padding=True,
                       truncation=True, max_length=256)
            max_new = min(320, int(enc["input_ids"].shape[1] * 2.5) + 16)
            gen = _model.generate(**enc, forced_bos_token_id=_tgt_id,
                                  max_new_tokens=max_new, num_beams=NUM_BEAMS)
            for i, t in zip(idx, _tok.batch_decode(gen, skip_special_tokens=True)):
                out[i] = t.strip()
    return out


def translate(text: str) -> dict:
    # --- проверка входа: как в stub.py (контракт 1.0) ---
    if not isinstance(text, str) or not text.strip():
        raise ApiError("empty_text", "Введите текст на китайском языке", 400)
    if len(text) > MAX_LEN:
        raise ApiError("text_too_long", f"Текст длиннее {MAX_LEN} символов", 400)
    chars = [c for c in text if not c.isspace()]
    if sum(_is_cjk(c) for c in chars) / len(chars) < MIN_CJK_SHARE:
        raise ApiError("not_chinese", "Текст должен быть на китайском языке", 400)

    # --- перевод ---
    lines = split_text(text)
    flat = [c for line in lines for c in line]
    try:
        done = iter(_translate_chunks(flat))
        translated = "\n".join(" ".join(next(done) for _ in line) for line in lines)
    except Exception as exc:  # noqa: BLE001 — любой сбой модели -> internal_error по контракту
        raise ApiError("internal_error", "Не удалось выполнить перевод", 500) from exc

    return {"translation": translated, "source_lang": SRC_LANG,
            "target_lang": TGT_LANG, "model_version": MODEL_VERSION}


if __name__ == "__main__":
    # Запустите один раз перед демонстрацией: скачает модель и проверит перевод.
    import time

    t0 = time.time()
    r = translate("我今天去商店买了一本书。\n星期六也不休息，你工作累不累？")
    print(r["translation"])
    print(f"Готово за {time.time() - t0:.1f} с (первый запуск включает загрузку модели).")
