"""SOTA 음성 감정 인식 모델 emotion2vec+ zero-shot 예측 (07_sota_baseline 노트북에서 사용).

funasr는 Colab에만 설치하므로 모델 클래스 안에서 임포트한다 (라벨 매핑 로직은 로컬에서도 self-check 가능).
self-check: 저장소 루트에서 `python -m src.sota`
"""
import numpy as np
from tqdm.auto import tqdm

from src.embed import SR, load_audio


def english(label):
    """'生气/angry' → 'angry' (emotion2vec 라벨은 '중국어/영어' 표기)."""
    return str(label).split("/")[-1].strip().lower()


def map_labels(model_labels, mapping):
    """mapping {우리 감정: 모델 클래스 영어 이름 또는 None} → ({우리 감정: 모델 출력 인덱스}, 대응 없는 우리 감정 리스트).

    결과 dict는 mapping 순서를 따른다."""
    idx = {english(l): i for i, l in enumerate(model_labels)}
    found = {ours: idx[str(m).lower()] for ours, m in mapping.items() if m is not None and str(m).lower() in idx}
    return found, [ours for ours in mapping if ours not in found]


def restrict(scores, cols):
    """모델 확률 (N, K) → cols 열만 남겨 합이 1이 되게 다시 정규화 (N, len(cols)). other·<unk> 등은 버린다."""
    p = np.asarray(scores, np.float64)[:, cols]
    return p / p.sum(1, keepdims=True).clip(min=1e-12)


class Emotion2Vec:
    """FunASR AutoModel 래퍼: wav 경로 리스트 → 문장 단위 클래스 확률 (n, K) float32. 추가 학습 없음.

    입력은 우리 모델과 같게 librosa 16kHz mono, 앞에서부터 최대 max_sec초 (src.embed.load_audio)."""

    def __init__(self, name, hub, max_sec, device="cuda"):
        from funasr import AutoModel
        self.max_sec = max_sec
        self.model = AutoModel(model=name, hub=hub, device=device, disable_update=True, disable_pbar=True)
        noise = np.random.default_rng(0).normal(0, 0.01, SR).astype(np.float32)  # 클래스 목록 확인용 1초
        self.labels = list(self._run(noise)["labels"])

    def _run(self, wav):
        return self.model.generate(wav, fs=SR, granularity="utterance", extract_embedding=False, output_dir=None)[0]

    def __call__(self, paths):
        out = []
        for p in tqdm(paths, desc="emotion2vec", leave=False):
            r = self._run(load_audio(p, self.max_sec))
            assert list(r["labels"]) == self.labels, f"클래스 순서가 바뀜: {p}"
            out.append(r["scores"])
        return np.asarray(out, np.float32)


if __name__ == "__main__":
    labels = ["生气/angry", "厌恶/disgusted", "恐惧/fearful", "开心/happy", "中立/neutral",
              "其他/other", "难过/sad", "吃惊/surprised", "<unk>"]
    cols, excluded = map_labels(labels, {"angry": "angry", "neutral": "Neutral", "sadness": "sad",
                                         "fear": "scared", "surprise": None})
    assert cols == {"angry": 0, "neutral": 4, "sadness": 6} and list(cols) == ["angry", "neutral", "sadness"]
    assert excluded == ["fear", "surprise"]
    s = np.array([[0.2, 0, 0, 0, 0.2, 0.5, 0.1, 0, 0], [0, 0, 0, 0, 0, 1.0, 0, 0, 0]])
    p = restrict(s, list(cols.values()))
    assert np.allclose(p[0], [0.4, 0.4, 0.2]) and np.allclose(p.sum(1)[0], 1) and (p[1] == 0).all()  # 전부 other면 0
    print("ok")
