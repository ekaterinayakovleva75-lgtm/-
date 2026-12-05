"""Заглушка модели: возвращает фиксированный ответ по контракту API версии 1.0.

Проверяет вход так же, как будет проверять реальная модель, чтобы веб-часть
могла отлаживать обработку ошибок заранее.
"""

MAX_LEN = 2000
MIN_CJK_SHARE = 0.3
LEVELS = ["HSK 1", "HSK 2", "HSK 3", "HSK 4", "HSK 5", "HSK 6", "HSK 7-9"]


class ApiError(Exception):
    """Ошибка по контракту: code и message попадают в ответ, http_status — в код ответа."""

    def __init__(self, code: str, message: str, http_status: int):
        super().__init__(message)
        self.code = code
        self.message = message
        self.http_status = http_status

    def to_dict(self) -> dict:
        return {"error": self.code, "message": self.message}


def _is_cjk(ch: str) -> bool:
    return "一" <= ch <= "鿿"


def predict(text: str) -> dict:
    if not isinstance(text, str) or not text.strip():
        raise ApiError("empty_text", "Введите текст на китайском языке", 400)
    if len(text) > MAX_LEN:
        raise ApiError(
            "text_too_long", f"Текст длиннее {MAX_LEN} символов", 400
        )
    chars = [c for c in text if not c.isspace()]
    if sum(_is_cjk(c) for c in chars) / len(chars) < MIN_CJK_SHARE:
        raise ApiError("not_chinese", "Текст должен быть на китайском языке", 400)

    probabilities = dict(zip(LEVELS, [0.01, 0.09, 0.82, 0.06, 0.01, 0.01, 0.00]))
    return {
        "level": "HSK 3",
        "level_id": 3,
        "confidence": 0.82,
        "probabilities": probabilities,
        "model_version": "stub-0.1",
    }


if __name__ == "__main__":
    print(predict("我今天去商店买了一本书。"))
