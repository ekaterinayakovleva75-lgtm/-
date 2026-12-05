from pydantic import BaseModel


class AnalyzeRequest(BaseModel):
    # Длину и язык текста проверяет predict() и возвращает ошибки по контракту
    # (empty_text, text_too_long, not_chinese). Если поставить здесь min_length/max_length,
    # FastAPI ответит своей ошибкой 422 в другом формате.
    text: str


class AnalyzeResponse(BaseModel):
    level: str
    level_id: int
    confidence: float
    probabilities: dict[str, float]
    model_version: str


class TranslateRequest(BaseModel):
    # Проверки те же, что у AnalyzeRequest: их делает translate() (ошибки по контракту)
    text: str


class TranslateResponse(BaseModel):
    translation: str
    source_lang: str
    target_lang: str
    model_version: str
