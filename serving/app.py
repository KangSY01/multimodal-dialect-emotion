"""감정 분류 서빙: 음성 → STT(faster-whisper) → 임베딩(XLS-R·KLUE-RoBERTa, src/embed.py) → audio_only·attention 분류기.

실행(레포 루트에서): uvicorn serving.app:app --port 8000
"""
import io
import json
import math
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

import librosa
import numpy as np
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from faster_whisper import WhisperModel, decode_audio

from src.data import f0_stats
from src.embed import SR, AudioEncoder, TextEncoder
from src.models import EmotionClassifier, predict

MODEL_DIR = Path(os.environ.get("MODEL_DIR", Path(__file__).parent / "models"))
EXAMPLE_DIR = Path(os.environ.get("EXAMPLE_DIR", Path(__file__).parent / "examples"))  # 데모 예시 wav (git 제외, 이미지엔 포함)
STATIC_DIR = Path(__file__).parent / "static"
CLASSIFIERS = ("audio_only", "attention")
WHISPER = "small"          # Dockerfile의 사전 다운로드와 같게
MAX_SEC = 30               # 업로드 최대 길이(초). 인코더는 json의 max_sec(앞부분)만 씀
MAX_BYTES = 20 * 1024 ** 2

M = {}  # load_models()가 채움. 테스트는 이걸 가짜로 바꾼다


def load_models():
    """분류기 2개 + 인코더 2개 + whisper를 CPU에 올려 M에 함수로 담는다."""
    cfgs = {m: json.loads((MODEL_DIR / f"{m}.json").read_text(encoding="utf-8")) for m in CLASSIFIERS}
    emb, labels = cfgs["attention"]["embedding"], cfgs["attention"]["labels"]
    assert all(c["embedding"] == emb and c["labels"] == labels for c in cfgs.values()), "분류기끼리 임베딩 설정·라벨이 다름"
    audio_enc = AudioEncoder(emb["audio_model"], emb["max_sec"], 1, device="cpu")
    text_enc = TextEncoder(emb["text_model"], emb["max_tokens"], 1, device="cpu")
    whisper = WhisperModel(WHISPER, device="cpu", compute_type="int8")
    max_len = int(emb["max_sec"] * SR)  # 학습 때 load_audio(duration=max_sec)와 같게 앞부분만

    def classifier(name):
        model = EmotionClassifier(**cfgs[name]["model"])
        model.load_state_dict(torch.load(MODEL_DIR / f"{name}.pt", map_location="cpu", weights_only=True))
        return lambda a, t: predict(model, torch.from_numpy(a)[None], torch.from_numpy(t)[None], "cpu")

    M.update(
        labels=labels,
        stt=lambda wav: " ".join(s.text.strip() for s in whisper.transcribe(wav, language="ko")[0]).strip(),
        audio_emb=lambda wav: audio_enc.batch([wav[:max_len]])[0],
        text_emb=lambda text: text_enc.batch([text])[0],
        clf={m: classifier(m) for m in CLASSIFIERS},
    )
    # 첫 요청이 느리지 않게 미리 한 번씩 (pyin numba JIT, whisper·인코더 첫 추론. 안 하면 첫 요청 +30~50초)
    tone = (0.3 * np.sin(2 * np.pi * 200 * np.arange(SR) / SR)).astype(np.float32)
    f0_range_st(tone)
    M["stt"](tone), M["audio_emb"](tone), M["text_emb"]("안녕하세요")


@asynccontextmanager
async def lifespan(_):
    load_models()
    yield
    M.clear()


app = FastAPI(title="multimodal-dialect-emotion", lifespan=lifespan)


@app.get("/health")
def health():
    if not M:
        raise HTTPException(503, "모델 로딩 중")
    return {"status": "ok", "models_loaded": True}


def f0_range_st(wav):
    """pyin F0 → 학습 때와 같은 정의(src.data.f0_stats: 유성음 F0의 5~95 백분위 범위, 반음). 유성음 없으면 None."""
    f0, _, _ = librosa.pyin(wav, fmin=65, fmax=600, sr=SR)
    v = f0_stats(f0.tolist())["f0_range_st"]
    return None if math.isnan(v) else round(float(v), 2)


@app.post("/predict")
def predict_endpoint(audio: UploadFile = File(...), text: str | None = Form(None)):
    t0 = time.perf_counter()
    data = audio.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, f"파일이 {MAX_BYTES // 1024 ** 2}MB를 넘습니다")
    try:
        wav = decode_audio(io.BytesIO(data), sampling_rate=SR)
    except Exception as e:
        raise HTTPException(400, f"오디오를 읽을 수 없습니다 (wav/mp3/m4a): {e}")
    duration = len(wav) / SR
    if duration < 0.1:
        raise HTTPException(400, "음성이 비어 있습니다")
    if duration > MAX_SEC:
        raise HTTPException(413, f"음성이 {MAX_SEC}초를 넘습니다 ({duration:.1f}초)")

    timing, t = {}, time.perf_counter()

    def lap(name):
        nonlocal t
        now = time.perf_counter()
        timing[name], t = round(now - t, 3), now

    text = (text or "").strip()
    stt_text = None if text else M["stt"](wav)  # 텍스트를 주면 STT는 건너뜀
    used_text = text or stt_text
    lap("stt")
    f0 = f0_range_st(wav)
    lap("f0")
    a, tx = M["audio_emb"](wav), M["text_emb"](used_text)
    lap("embed")
    out = {}
    for name in CLASSIFIERS:
        p, w = M["clf"][name](a, tx)
        out[name] = {"label": M["labels"][int(p[0].argmax())],
                     "probs": {l: round(float(v), 4) for l, v in zip(M["labels"], p[0])}}
        if w is not None:
            out[name]["modal_weights"] = {"audio": round(float(w[0, 0]), 4), "text": round(float(w[0, 1]), 4)}
    lap("classify")
    timing["total"] = round(time.perf_counter() - t0, 3)
    return {"stt_text": stt_text, "used_text": used_text, "duration": round(duration, 2), "f0_range_st": f0,
            **out, "timing_sec": timing}


@app.get("/examples")
def examples():
    """serving/examples/의 wav 파일 이름 목록 (데모 페이지 예시 버튼)."""
    return sorted(p.name for p in EXAMPLE_DIR.glob("*.wav")) if EXAMPLE_DIR.is_dir() else []


@app.get("/examples/{name}")
def example(name: str):
    if name not in examples():  # 목록에 있는 이름만 → 경로 조작 차단
        raise HTTPException(404, "예시가 없습니다")
    return FileResponse(EXAMPLE_DIR / name, media_type="audio/wav")


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
