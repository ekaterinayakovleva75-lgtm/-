"""Обёртка модели по контракту API версии 1.0: predict(text) -> dict.

Заменяет stub.py: валидация входа и формат ответов те же, ApiError берётся из stub.py,
поэтому веб-часть может переключиться заменой одной строки импорта:
    from model_api import predict, ApiError

Модель: дообученный bert-base-chinese на нормализованных текстах (папка bert_hsk_norm,
создаётся скриптом 6). Путь можно задать переменной окружения HSK_MODEL_DIR.
"""
import os
import re
import threading
import unicodedata

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from stub import LEVELS, MAX_LEN, MIN_CJK_SHARE, ApiError  # noqa: F401  (ApiError реэкспортируется)

MODEL_VERSION = "bert-0.1"
MODEL_DIR = os.environ.get(
    "HSK_MODEL_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "bert_hsk_norm")
)
INFERENCE_MODE = "chunked"   # "chunked" или "head" — как выбрано по val в скрипте 7
CHUNK, MIN_TAIL, BATCH = 510, 50, 8

_lock = threading.Lock()
_tok = None
_model = None
_device = None


def _load():
    """Ленивая загрузка модели при первом запросе (потокобезопасно)."""
    global _tok, _model, _device
    if _model is None:
        with _lock:
            if _model is None:
                tok = AutoTokenizer.from_pretrained(MODEL_DIR)
                model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
                _device = "cuda" if torch.cuda.is_available() else "cpu"
                _tok = tok
                _model = model.to(_device).eval()


def _is_cjk(ch: str) -> bool:
    return "一" <= ch <= "鿿"


def _normalize(text: str) -> str:
    """Та же нормализация, что при обучении: NFKC и удаление всех пробелов и переносов строк."""
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", text))


def _chunks(t: str) -> list:
    if INFERENCE_MODE == "head":
        return [_tok(t, truncation=True, max_length=512)["input_ids"]]
    ids = _tok(t, add_special_tokens=False)["input_ids"]
    parts = [ids[i:i + CHUNK] for i in range(0, len(ids), CHUNK)] or [[]]
    if len(parts) > 1 and len(parts[-1]) < MIN_TAIL:
        parts = parts[:-1]
    return [[_tok.cls_token_id] + p + [_tok.sep_token_id] for p in parts]


@torch.no_grad()
def _probs(text: str) -> np.ndarray:
    _load()
    chunks = _chunks(_normalize(text))
    outs, weights = [], []
    for i in range(0, len(chunks), BATCH):
        part = chunks[i:i + BATCH]
        width = max(len(c) for c in part)
        inp = torch.zeros(len(part), width, dtype=torch.long)
        att = torch.zeros_like(inp)
        for k, c in enumerate(part):
            inp[k, :len(c)] = torch.tensor(c)
            att[k, :len(c)] = 1
        logits = _model(input_ids=inp.to(_device), attention_mask=att.to(_device)).logits
        outs.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())
        weights += [len(c) for c in part]
    p, w = np.concatenate(outs), np.array(weights, dtype=float)
    return (p * w[:, None]).sum(0) / w.sum()


def predict(text: str) -> dict:
    # --- проверка входа: как в stub.py (контракт 1.0) ---
    if not isinstance(text, str) or not text.strip():
        raise ApiError("empty_text", "Введите текст на китайском языке", 400)
    if len(text) > MAX_LEN:
        raise ApiError("text_too_long", f"Текст длиннее {MAX_LEN} символов", 400)
    chars = [c for c in text if not c.isspace()]
    if sum(_is_cjk(c) for c in chars) / len(chars) < MIN_CJK_SHARE:
        raise ApiError("not_chinese", "Текст должен быть на китайском языке", 400)

    # --- предсказание ---
    try:
        p = _probs(text)
    except Exception as exc:  # любая сбойная ситуация модели -> internal_error по контракту
        raise ApiError("internal_error", "Внутренняя ошибка модели", 500) from exc

    probabilities = {lvl: round(float(v), 4) for lvl, v in zip(LEVELS, p)}
    i = int(np.argmax(p))
    return {
        "level": LEVELS[i],
        "level_id": i + 1,                       # 1..7, 7 = HSK 7-9
        "confidence": probabilities[LEVELS[i]],
        "probabilities": probabilities,
        "model_version": MODEL_VERSION,
    }


if __name__ == "__main__":
    import time

    samples = [
        "我今天去商店买了一本书。",
        "星期六也不休息，你工作累不累？没关系，星期天我有不少时间休息。",
        "唐太宗李世民堪称中国古代少有的开明君主。他登上皇位后，吸取历史上的教训，广开言路，鼓励大臣们多提意见。",
    ]
    for s in samples:
        t0 = time.time()
        r = predict(s)
        assert set(r) == {"level", "level_id", "confidence", "probabilities", "model_version"}
        assert abs(sum(r["probabilities"].values()) - 1) < 1e-3 and r["level"] in LEVELS
        print(f"{r['level']} ({r['confidence']}) за {time.time() - t0:.2f} с — {s[:20]}…")

    long_text = ("今天天气很好，我们一起去公园玩吧。公园里有很多人，大家都很高兴。" * 80)[:2000]
    t0 = time.time()
    r = predict(long_text)
    print(f"Текст 2000 символов: {r['level']} ({r['confidence']}) за {time.time() - t0:.2f} с (по контракту до 3 с)")

    for bad, code in [("", "empty_text"), ("   ", "empty_text"), ("好" * 2001, "text_too_long"),
                      ("Hello world", "not_chinese"), ("。。。！！！", "not_chinese")]:
        try:
            predict(bad)
            raise SystemExit(f"Ожидалась ошибка {code} для {bad[:15]!r}")
        except ApiError as e:
            assert e.code == code, (e.code, code)
    print("Проверки ошибок по контракту пройдены.")
