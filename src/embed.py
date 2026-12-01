"""고정된 사전학습 인코더로 임베딩 추출 (03_embed 노트북에서 사용).

torch·transformers는 Colab에만 있어서 인코더 안에서 임포트한다 (청크·정렬 로직은 로컬에서도 self-check 가능).
"""
import hashlib
import math
import os
import time
from pathlib import Path

import numpy as np
from tqdm.auto import tqdm

SR = 16000


def load_audio(path, max_sec):
    """16kHz mono로 로드(원본 샘플링레이트에서 리샘플), 앞에서부터 최대 max_sec초."""
    import librosa
    y, _ = librosa.load(path, sr=SR, mono=True, duration=max_sec)
    return y


def audio_lengths(paths, max_sec):
    """정렬용 길이(초). 헤더만 읽어서 빠르다."""
    import librosa
    return [min(librosa.get_duration(path=p), max_sec) for p in tqdm(paths, desc="길이", leave=False)]


def embed_sorted(fn, items, lengths, batch_size, desc=""):
    """길이순(긴 것부터 → OOM이면 바로 드러남)으로 배치를 만들어 fn(list) → (b, ...) 배열, 원래 순서로 되돌려 쌓는다."""
    order = np.argsort(lengths, kind="stable")[::-1]
    out = [None] * len(items)
    for i in tqdm(range(0, len(order), batch_size), desc=desc, leave=False):
        idx = order[i:i + batch_size]
        for j, e in zip(idx, fn([items[j] for j in idx])):
            out[j] = e
    return np.stack(out)


def run_chunked(fn, inputs, out_dir, chunk_size=2000, tag=""):
    """inputs를 chunk_size개씩 fn(list) → 배열로 바꿔 out_dir_<해시>/00000.npy… 에 저장, 전부 이어 붙여 반환.

    이미 있는 청크는 건너뛴다(세션이 끊겨도 이어서 실행). 폴더 이름에 (tag, inputs) 해시를 붙여서
    입력·모델·설정이 바뀌면 예전 청크를 재사용하지 않는다.
    """
    h = hashlib.md5(repr((tag, list(inputs))).encode()).hexdigest()[:10]
    d = Path(f"{out_dir}_{h}")
    d.mkdir(parents=True, exist_ok=True)
    n = math.ceil(len(inputs) / chunk_size)
    paths = [d / f"{k:05d}.npy" for k in range(n)]
    todo = [k for k in range(n) if not paths[k].exists()]
    print(f"{d.name}: {len(inputs)}개, 청크 {n}개 (남은 청크 {len(todo)}개)")
    t0 = time.time()
    for done, k in enumerate(todo, 1):
        arr = fn(inputs[k * chunk_size:(k + 1) * chunk_size])
        tmp = paths[k].with_suffix(".tmp")
        with open(tmp, "wb") as f:  # 저장 도중 끊겨도 깨진 청크가 남지 않게 임시 파일 → 이름 변경
            np.save(f, arr)
        os.replace(tmp, paths[k])
        el = time.time() - t0
        print(f"  청크 {k + 1}/{n} 저장 | 경과 {el / 60:.1f}분 | 남은 예상 {el / done * (len(todo) - done) / 60:.1f}분")
    return np.concatenate([np.load(p) for p in paths])


class AudioEncoder:
    """wav2vec2 계열: 모든 hidden state(입력 임베딩 + 각 층)의 시간축 평균(패딩 프레임 제외) → (b, 층 수, dim) fp16.

    device="cpu"면 autocast 없이 fp32로 계산 (서빙용)."""

    def __init__(self, name, max_sec, batch_size, device="cuda"):
        import torch
        from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model
        self.torch, self.max_sec, self.batch_size, self.dev = torch, max_sec, batch_size, torch.device(device)
        # XLS-R 사전학습 설정과 같음: 문장별 정규화, 패딩이 있으므로 attention mask 사용
        self.fe = Wav2Vec2FeatureExtractor(feature_size=1, sampling_rate=SR, padding_value=0.0,
                                           do_normalize=True, return_attention_mask=True)
        self.model = Wav2Vec2Model.from_pretrained(name).to(self.dev).eval()

    def batch(self, wavs):
        torch = self.torch
        x = self.fe(wavs, sampling_rate=SR, padding=True, return_tensors="pt")
        with torch.no_grad(), torch.autocast(self.dev.type, dtype=torch.float16, enabled=self.dev.type == "cuda"):
            hs = self.model(x.input_values.to(self.dev), attention_mask=x.attention_mask.to(self.dev),
                            output_hidden_states=True).hidden_states
            frames = self.model._get_feat_extract_output_lengths(x.attention_mask.sum(1)).to(self.dev)
            mask = (torch.arange(hs[0].shape[1], device=self.dev)[None] < frames[:, None]).float().unsqueeze(-1)
            # 층마다 fp32로 합산 (fp16 합은 큰 활성값에서 넘칠 수 있음)
            emb = torch.stack([(h.float() * mask).sum(1) for h in hs], 1) / frames[:, None, None]
        return emb.half().cpu().numpy()

    def __call__(self, paths):
        """wav 경로 리스트 → (n, 층 수, dim) fp16."""
        lengths = audio_lengths(paths, self.max_sec)
        return embed_sorted(lambda ps: self.batch([load_audio(p, self.max_sec) for p in ps]),
                            paths, lengths, self.batch_size, "audio")


class TextEncoder:
    """마지막 층 평균 풀링(패딩 토큰 제외) → (b, dim) fp16."""

    def __init__(self, name, max_length, batch_size, device="cuda"):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch, self.max_length, self.batch_size, self.dev = torch, max_length, batch_size, torch.device(device)
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModel.from_pretrained(name).to(self.dev).eval()

    def batch(self, texts):
        torch = self.torch
        x = self.tok(texts, padding=True, truncation=True, max_length=self.max_length, return_tensors="pt").to(self.dev)
        with torch.no_grad(), torch.autocast(self.dev.type, dtype=torch.float16, enabled=self.dev.type == "cuda"):
            h = self.model(**x).last_hidden_state.float()
        m = x["attention_mask"].unsqueeze(-1).float()
        return ((h * m).sum(1) / m.sum(1)).half().cpu().numpy()

    def __call__(self, texts):
        """텍스트 리스트 → (n, dim) fp16. 길이 정렬은 글자 수 기준."""
        return embed_sorted(self.batch, texts, [len(t) for t in texts], self.batch_size, "text")


if __name__ == "__main__":
    import tempfile

    # embed_sorted: 길이순으로 배치를 돌아도 결과는 원래 순서
    seen = []
    def fake(batch):
        seen.append(batch)
        return np.array([[len(s)] for s in batch])
    items = ["aaa", "b", "cccccc", "dd", ""]
    out = embed_sorted(fake, items, [len(s) for s in items], batch_size=2)
    assert out[:, 0].tolist() == [3, 1, 6, 2, 0]
    assert seen[0] == ["cccccc", "aaa"]  # 긴 것부터

    # run_chunked: 청크 저장 → 다시 부르면 건너뜀, 입력이 바뀌면 새 폴더
    with tempfile.TemporaryDirectory() as tmp:
        calls = []
        def f(xs):
            calls.append(len(xs))
            return np.array(xs, dtype=np.float16)[:, None]
        xs = list(range(5))
        a = run_chunked(f, xs, f"{tmp}/t", chunk_size=2)
        assert a[:, 0].tolist() == xs and calls == [2, 2, 1]
        os.remove(next(Path(tmp).glob("t_*/00001.npy")))  # 중간 청크가 없어진 상황 = 끊긴 세션
        b = run_chunked(f, xs, f"{tmp}/t", chunk_size=2)
        assert (a == b).all() and calls == [2, 2, 1, 2]
        run_chunked(f, xs[:4], f"{tmp}/t", chunk_size=2)
        assert len(list(Path(tmp).glob("t_*"))) == 2
    print("ok")
