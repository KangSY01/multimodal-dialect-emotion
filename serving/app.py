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
from fastapi.responses import HTMLResponse
from faster_whisper import WhisperModel, decode_audio

from src.data import f0_stats
from src.embed import SR, AudioEncoder, TextEncoder
from src.models import EmotionClassifier, predict

MODEL_DIR = Path(os.environ.get("MODEL_DIR", Path(__file__).parent / "models"))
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
    f0_range_st(np.sin(2 * np.pi * 200 * np.arange(SR) / SR).astype(np.float32))  # pyin numba JIT 미리 (안 하면 첫 요청 +30초)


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


@app.get("/", response_class=HTMLResponse)
def index():
    return PAGE


PAGE = """<!doctype html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>방언 감정 인식 데모</title>
<style>
body{font-family:system-ui,"Malgun Gothic",sans-serif;max-width:760px;margin:2rem auto;padding:0 1rem;color:#222;background:#fff}
form{display:grid;gap:.7rem;padding:1rem;border:1px solid #ddd;border-radius:8px}
textarea{width:100%;min-height:3.5rem;box-sizing:border-box;font:inherit}
button{justify-self:start;padding:.45rem 1.4rem;font:inherit;cursor:pointer}
dl{display:grid;grid-template-columns:7.5rem 1fr;gap:.35rem .8rem}dt{color:#666}dd{margin:0}
.row{display:grid;grid-template-columns:5.5rem 1fr 7.5rem;align-items:center;gap:.6rem;margin:.35rem 0}
.bars{display:grid;gap:2px}.bar{height:.75rem;border-radius:2px;min-width:1px}
.a{background:#4c78a8}.m{background:#f58518}.t{background:#54a24b}
.num{font-variant-numeric:tabular-nums;font-size:.85rem;color:#444}
.key{display:inline-block;width:.8rem;height:.8rem;border-radius:2px;vertical-align:-1px;margin:0 .3rem 0 .9rem}
.w{display:flex;height:1.4rem;border-radius:4px;overflow:hidden;color:#fff;font-size:.8rem}
.w div{display:flex;align-items:center;justify-content:center;white-space:nowrap}
.err{color:#b00020}
</style></head><body>
<h1>방언 감정 인식 데모</h1>
<p>음성 단독(<b>audio_only</b>)과 멀티모달(<b>attention</b>: 음성+텍스트)의 7감정 예측을 비교합니다.</p>
<form id="f">
  <label>음성 파일 (wav/mp3/m4a, 30초 이하)<br><input type="file" name="audio" accept=".wav,.mp3,.m4a,audio/*" required></label>
  <label>텍스트 (비우면 STT 결과 사용)<br><textarea name="text" placeholder="예: 밥 뭇나"></textarea></label>
  <button>분석</button>
</form>
<p id="status" role="status" aria-live="polite"></p>
<div id="out" hidden>
  <dl id="meta"></dl>
  <h2>감정 확률</h2>
  <p><span class="key a"></span>음성 단독: <b id="la"></b><span class="key m"></span>멀티모달: <b id="lm"></b></p>
  <div id="bars"></div>
  <h2>모달 가중치 (attention)</h2>
  <div class="w" id="w"></div>
</div>
<script>
const $ = id => document.getElementById(id);
const pct = p => (100 * p).toFixed(1) + '%';
function el(tag, text, cls, style) {
  const e = document.createElement(tag);
  if (text != null) e.textContent = text;
  if (cls) e.className = cls;
  if (style) e.style.cssText = style;
  return e;
}
$('f').onsubmit = async e => {
  e.preventDefault();
  const btn = e.target.querySelector('button'), fd = new FormData(e.target);
  if (!fd.get('text').trim()) fd.delete('text');
  btn.disabled = true;
  $('status').className = '';
  $('status').textContent = '분석 중… (CPU라 수십 초 걸릴 수 있어요)';
  try {
    const r = await fetch('/predict', {method: 'POST', body: fd});
    const d = await r.json();
    if (!r.ok) throw new Error(d.detail || r.statusText);
    render(d);
    $('status').textContent = '';
  } catch (err) {
    $('status').className = 'err';
    $('status').textContent = '오류: ' + err.message;
  } finally { btn.disabled = false; }
};
function render(d) {
  const meta = {
    'STT 결과': d.stt_text ?? '(입력한 텍스트 사용, STT 생략)',
    '사용한 텍스트': d.used_text || '(빈 문자열)',
    '길이': d.duration + '초',
    'F0 범위': d.f0_range_st == null ? '측정 불가 (유성음 없음)' : d.f0_range_st + ' 반음 (5~95 백분위)',
    '처리 시간': Object.entries(d.timing_sec).map(([k, v]) => `${k} ${v}s`).join(' · '),
  };
  $('meta').replaceChildren(...Object.entries(meta).flatMap(([k, v]) => [el('dt', k), el('dd', v)]));
  $('la').textContent = d.audio_only.label;
  $('lm').textContent = d.attention.label;
  $('bars').replaceChildren(...Object.keys(d.audio_only.probs).map(l => {
    const pa = d.audio_only.probs[l], pm = d.attention.probs[l], row = el('div', null, 'row'), bars = el('div', null, 'bars');
    bars.append(el('div', null, 'bar a', `width:${pct(pa)}`), el('div', null, 'bar m', `width:${pct(pm)}`));
    row.append(el('span', l), bars, el('span', `${pct(pa)} / ${pct(pm)}`, 'num'));
    return row;
  }));
  const w = d.attention.modal_weights;
  $('w').replaceChildren(el('div', `음성 ${pct(w.audio)}`, 'a', `width:${pct(w.audio)}`),
                         el('div', `텍스트 ${pct(w.text)}`, 't', `width:${pct(w.text)}`));
  $('out').hidden = false;
}
</script>
</body></html>
"""
