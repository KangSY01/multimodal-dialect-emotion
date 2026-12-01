"""모델을 가짜로 바꿔 /health·/predict 응답 형식만 검사. 실행(레포 루트): python -m pytest tests"""
import io
import sys
import wave
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serving import app as srv  # noqa: E402

LABELS = ["angry", "disgust", "fear", "happiness", "neutral", "sadness", "surprise"]


def fake_load():
    p = np.full((1, 7), 1 / 7)
    srv.M.update(labels=LABELS, stt=lambda wav: "밥 뭇나",
                 audio_emb=lambda wav: np.zeros((25, 1024), np.float16), text_emb=lambda t: np.zeros(768, np.float16),
                 clf={"audio_only": lambda a, t: (p, None), "attention": lambda a, t: (p, np.array([[0.3, 0.7]]))})


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(srv, "load_models", fake_load)
    with TestClient(srv.app) as c:
        yield c


def sine_wav(sec=1.0, hz=200, sr=16000):
    t = np.arange(int(sec * sr)) / sr
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(sr)
        w.writeframes((0.3 * np.sin(2 * np.pi * hz * t) * 32767).astype(np.int16).tobytes())
    return buf.getvalue()


def test_health(client):
    assert client.get("/health").json() == {"status": "ok", "models_loaded": True}


def test_predict_uses_stt_without_text(client):
    d = client.post("/predict", files={"audio": ("a.wav", sine_wav(), "audio/wav")}).json()
    assert d["stt_text"] == d["used_text"] == "밥 뭇나"
    assert d["duration"] == 1.0 and d["f0_range_st"] is not None and d["f0_range_st"] < 1  # 순음 → 범위 ≈ 0
    for m in ("audio_only", "attention"):
        assert d[m]["label"] in LABELS and list(d[m]["probs"]) == LABELS
        assert abs(sum(d[m]["probs"].values()) - 1) < 1e-3
    assert "modal_weights" not in d["audio_only"] and d["attention"]["modal_weights"] == {"audio": 0.3, "text": 0.7}
    assert set(d["timing_sec"]) == {"stt", "f0", "embed", "classify", "total"}


def test_predict_uses_given_text(client):
    d = client.post("/predict", files={"audio": ("a.wav", sine_wav(), "audio/wav")}, data={"text": " 밥 먹었니 "}).json()
    assert d["stt_text"] is None and d["used_text"] == "밥 먹었니"


def test_predict_rejects_bad_audio(client):
    assert client.post("/predict", files={"audio": ("a.wav", b"not audio", "audio/wav")}).status_code == 400
    assert client.post("/predict", files={"audio": ("a.wav", sine_wav(31), "audio/wav")}).status_code == 413


def test_demo_page_and_examples(client, monkeypatch, tmp_path):
    assert "억양 때문에" in client.get("/").text
    assert client.get("/static/app.js").status_code == 200
    (tmp_path / "b.wav").write_bytes(sine_wav())
    (tmp_path / "a.wav").write_bytes(sine_wav())
    (tmp_path / "note.txt").write_text("x")
    monkeypatch.setattr(srv, "EXAMPLE_DIR", tmp_path)
    assert client.get("/examples").json() == ["a.wav", "b.wav"]
    r = client.get("/examples/a.wav")
    assert r.status_code == 200 and r.headers["content-type"] == "audio/wav" and r.content == sine_wav()
    assert client.get("/examples/note.txt").status_code == 404
    assert client.get("/examples/..%2Fapp.py").status_code == 404
    monkeypatch.setattr(srv, "EXAMPLE_DIR", tmp_path / "none")
    assert client.get("/examples").json() == []
