import os
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from schemas import AnalyzeRequest, AnalyzeResponse, TranslateRequest, TranslateResponse

# Задание 3 — работаем с заглушкой.
# Задание 4 — заменить эту строку на:  from model_api import predict, ApiError
# from stub import predict, ApiError
from model_api import predict, ApiError
from translate_api import translate, preload as preload_translator

BASE_DIR = Path(__file__).resolve().parent


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Модель перевода загружается в фоне при старте, чтобы первый запрос не ждал загрузку.
    # Отключить: переменная окружения NLLB_PRELOAD=0
    if os.environ.get("NLLB_PRELOAD", "1") != "0":
        threading.Thread(target=preload_translator, daemon=True).start()
    yield


app = FastAPI(title="HSK Text Analyzer", lifespan=lifespan)


@app.exception_handler(ApiError)
async def api_error_handler(request: Request, exc: ApiError):
    # Ошибка по контракту: {"error": "код", "message": "текст"} и нужный HTTP-статус
    return JSONResponse(status_code=exc.http_status, content=exc.to_dict())


@app.post("/api/analyze", response_model=AnalyzeResponse)
def analyze(payload: AnalyzeRequest):
    return predict(payload.text)


@app.post("/api/translate", response_model=TranslateResponse)
def translate_text(payload: TranslateRequest):
    return translate(payload.text)


# Строка с mount — последняя: иначе она перехватит все адреса, включая /api
app.mount("/", StaticFiles(directory=BASE_DIR / "static", html=True), name="static")
