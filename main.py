from fastapi.middleware.cors import CORSMiddleware
import os
import requests
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from schemas import AnalyzeRequest, AnalyzeResponse, TranslateRequest, TranslateResponse
from model_api import predict, ApiError
from translate_api import translate, preload as preload_translator

# --- БЛОК СКАЧИВАНИЯ МОДЕЛИ ---
MODEL_URL = "https://github.com/nesterovadinara/-/releases/download/madel/model.safetensors"
MODEL_DIR = "bert_hsk_norm"
MODEL_PATH = os.path.join(MODEL_DIR, "model.safetensors")

if not os.path.exists(MODEL_PATH):
    print("Скачиваем тяжелую модель с GitHub Releases...")
    os.makedirs(MODEL_DIR, exist_ok=True)
    with requests.get(MODEL_URL, stream=True) as r:
        r.raise_for_status()
        with open(MODEL_PATH, 'wb') as f:
            for chunk in r.iter_content(chunk_size=8192):
                f.write(chunk)
    print("Модель успешно скачана!")
# ------------------------------

# ИСПРАВЛЕНО: добавлены подчеркивания file
BASE_DIR = Path(__file__).resolve().parent 


@asynccontextmanager
async def lifespan(app: FastAPI):
    if os.environ.get("NLLB_PRELOAD", "1") != "0":
        threading.Thread(target=preload_translator, daemon=True).start()
    yield


# ИСПРАВЛЕНО: добавлена строка создания приложения!
app = FastAPI(title="HSK Text Analyzer", lifespan=lifespan)


# Теперь CORS добавляется к существующему app
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.exception_handler(ApiError)
async def api_error_handler(request: Request, exc: ApiError):
    return JSONResponse(status_code=exc.http_status, content=exc.to_dict())


@app.post("/api/analyze", response_model=AnalyzeResponse)
def analyze(payload: AnalyzeRequest):
    return predict(payload.text)


@app.post("/api/translate", response_model=TranslateResponse)
def translate_text(payload: TranslateRequest):
    return translate(payload.text)


# Строка с mount — последняя
app.mount("/", StaticFiles(directory=BASE_DIR / "static", html=True), name="static")
