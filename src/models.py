"""임베딩 기반 감정 분류기·학습·평가 함수 (04_train_eval 노트북, 서빙에서 사용)."""
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score

MODES = ("audio_only", "text_only", "early", "attention")  # late fusion은 학습 없이 audio_only·text_only 확률을 섞음


def _proj(d_in, d_out, dropout):
    return nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, d_out), nn.ReLU(), nn.Dropout(dropout))


class EmotionClassifier(nn.Module):
    """음성: 25개 층 softmax 가중합(학습) → 투영 / 텍스트: 투영. mode에 따라 하나만 쓰거나 합친다.

    early: 두 투영 벡터 연결 → MLP
    attention: 투영 벡터마다 점수 → softmax 모달 가중치로 가중합 → MLP (샘플별 [음성, 텍스트] 가중치 반환)
    """

    def __init__(self, mode, n_classes, n_layers=25, d_audio=1024, d_text=768, d_proj=256, hidden=256, dropout=0.3):
        super().__init__()
        assert mode in MODES, mode
        self.config = dict(mode=mode, n_classes=n_classes, n_layers=n_layers, d_audio=d_audio, d_text=d_text,
                           d_proj=d_proj, hidden=hidden, dropout=dropout)
        self.mode = mode
        self.use_audio, self.use_text = mode != "text_only", mode != "audio_only"
        if self.use_audio:
            self.layer_logits = nn.Parameter(torch.zeros(n_layers))  # 0 → 처음엔 균등 가중치
            self.audio_proj = _proj(d_audio, d_proj, dropout)
        if self.use_text:
            self.text_proj = _proj(d_text, d_proj, dropout)
        if mode == "attention":
            self.score = nn.Sequential(nn.Linear(d_proj, d_proj // 4), nn.Tanh(), nn.Linear(d_proj // 4, 1))
        d_in = 2 * d_proj if mode == "early" else d_proj
        self.head = nn.Sequential(nn.Linear(d_in, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, n_classes))

    def layer_weights(self):
        return self.layer_logits.softmax(0)

    def forward(self, audio=None, text=None):
        """audio (B, 층, d_audio), text (B, d_text) → (logits, 모달 가중치 (B, 2)[음성, 텍스트] 또는 None)."""
        hs = []
        if self.use_audio:
            hs.append(self.audio_proj((self.layer_weights()[:, None] * audio).sum(1)))
        if self.use_text:
            hs.append(self.text_proj(text))
        w = None
        if self.mode == "early":
            h = torch.cat(hs, -1)
        elif self.mode == "attention":
            H = torch.stack(hs, 1)
            w = self.score(H).squeeze(-1).softmax(-1)
            h = (w.unsqueeze(-1) * H).sum(1)
        else:
            h = hs[0]
        return self.head(h), w


def macro_f1(y, pred, n_classes):
    return f1_score(y, pred, average="macro", labels=list(range(n_classes)), zero_division=0)


def class_weights(y, n_classes):
    """가중 cross-entropy용: n / (클래스 수 × 클래스 빈도). 없는 클래스는 0."""
    c = np.bincount(y, minlength=n_classes).astype(float)
    return np.divide(len(y), n_classes * c, out=np.zeros_like(c), where=c > 0)


@torch.no_grad()
def predict(model, audio, text, device, batch_size=1024):
    """→ (확률 (N, C), 모달 가중치 (N, 2) 또는 None) numpy. 입력은 fp16도 됨."""
    model.eval()
    ps, ws = [], []
    for i in range(0, len(audio), batch_size):
        a = audio[i:i + batch_size].to(device).float() if model.use_audio else None
        t = text[i:i + batch_size].to(device).float() if model.use_text else None
        logits, w = model(a, t)
        ps.append(logits.softmax(-1).cpu())
        if w is not None:
            ws.append(w.cpu())
    return torch.cat(ps).numpy(), (torch.cat(ws).numpy() if ws else None)


def seed_summary(P):
    """시드별 확률 P (S, N, C) → (다수결 예측 (N,), 최대 확률 (N,), 엔트로피 (N,) nat).

    다수결이 동률이면 시드 평균 확률이 큰 클래스. 최대 확률·엔트로피는 시드마다 구해 평균
    (개별 모델의 확신도. 시드 평균 확률로 구하면 앙상블이라 덜 확신하는 쪽으로 치우침).
    """
    votes = (P.argmax(-1)[..., None] == np.arange(P.shape[-1])).sum(0)  # (N, C)
    pred = np.where(votes == votes.max(1, keepdims=True), P.mean(0), -1).argmax(1)
    entropy = -(P * np.log(np.clip(P, 1e-12, None))).sum(-1).mean(0)
    return pred, P.max(-1).mean(0), entropy


def train_model(mode, train, val, n_classes, seed, device, lr=1e-3, weight_decay=1e-2, batch_size=256,
                max_epochs=50, patience=5, **model_kw):
    """train/val = (audio, text, y) 텐서. 가중 CE로 학습, val macro-F1이 patience 에폭 동안 안 오르면 멈추고
    최고 시점 가중치로 되돌린다 → (model, 최고 val macro-F1, 에폭별 val macro-F1)."""
    torch.manual_seed(seed)
    model = EmotionClassifier(mode, n_classes, **model_kw).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    cw = torch.tensor(class_weights(train[2].numpy(), n_classes), dtype=torch.float32, device=device)
    g = torch.Generator().manual_seed(seed)
    best, best_state, bad, hist = -1.0, None, 0, []
    for _ in range(max_epochs):
        model.train()
        for idx in torch.randperm(len(train[2]), generator=g).split(batch_size):
            a, t, y = (x[idx.to(x.device)].to(device) for x in train)
            loss = F.cross_entropy(model(a.float(), t.float())[0], y, weight=cw)
            opt.zero_grad()
            loss.backward()
            opt.step()
        f1 = macro_f1(val[2].numpy(), predict(model, val[0], val[1], device)[0].argmax(1), n_classes)
        hist.append(f1)
        if f1 > best:
            best, bad = f1, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model, best, hist


def best_late_alpha(p_audio, p_text, y, grid=np.linspace(0, 1, 21)):
    """late fusion: p = α·p_audio + (1-α)·p_text, val macro-F1이 가장 높은 α → (α, F1)."""
    n = p_audio.shape[1]
    scores = [macro_f1(y, (a * p_audio + (1 - a) * p_text).argmax(1), n) for a in grid]
    k = int(np.argmax(scores))
    return float(grid[k]), scores[k]


def temperature_scale(P, T):
    """확률 P (N, C) → softmax(log P / T). log P는 logit과 행마다 상수만 달라 softmax 결과가 같다
    (late fusion처럼 확률을 섞은 출력에도 그대로 적용). argmax는 바뀌지 않는다."""
    z = np.log(np.clip(P, 1e-12, None)) / T
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def fit_temperature(P, y, bounds=(0.05, 20.0)):
    """val 확률 P (N, C)·정답 y → NLL이 가장 작은 temperature T (log T 1차원 탐색)."""
    from scipy.optimize import minimize_scalar
    rows = np.arange(len(y))
    nll = lambda logt: -np.log(np.clip(temperature_scale(P, np.exp(logt))[rows, y], 1e-12, None)).mean()
    return float(np.exp(minimize_scalar(nll, bounds=np.log(bounds), method="bounded").x))


def ece(P, y, n_bins=15):
    """expected calibration error: 최대 확률을 n_bins개 등간격 구간으로 나눠 |정확도 - 평균 확신도|의 문장 수 가중 평균."""
    conf, correct = P.max(1), P.argmax(1) == y
    b = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    return float(sum(abs(correct[b == k].mean() - conf[b == k].mean()) * (b == k).mean()
                     for k in range(n_bins) if (b == k).any()))


def speaker_bootstrap(df, metrics, regions=("gs", "cc"), n_boot=1000, seed=0):
    """지역별 지표(문장 평균)와 격차(regions[0] - regions[1])의 95% CI. 화자 단위로 복원추출(화자 내 문장은 통째로).

    df: region, speaker_id, metrics 컬럼. → 긴 표 (metric, group[지역명 또는 'gap'], value, lo, hi, n_speakers)
    """
    rng = np.random.default_rng(seed)
    point, boots, n_spk = {}, {}, {}
    for r in regions:
        g = df[df["region"] == r].groupby("speaker_id")[list(metrics)]
        s, n = g.sum().to_numpy(), g.size().to_numpy()
        n_spk[r] = len(n)
        if len(n) == 0:  # 하위 집단에서 한 지역이 비면 NaN
            point[r], boots[r] = np.full(len(metrics), np.nan), np.full((n_boot, len(metrics)), np.nan)
            continue
        point[r] = s.sum(0) / n.sum()
        idx = rng.integers(0, len(n), (n_boot, len(n)))
        boots[r] = s[idx].sum(1) / n[idx].sum(1)[:, None]
    a, b = regions
    groups = [(a, point[a], boots[a], n_spk[a]), (b, point[b], boots[b], n_spk[b]),
              ("gap", point[a] - point[b], boots[a] - boots[b], n_spk[a] + n_spk[b])]
    rows = []
    for k, m in enumerate(metrics):
        for name, pt, bs, ns in groups:
            lo, hi = np.percentile(bs[:, k], [2.5, 97.5])
            rows.append({"metric": m, "group": name, "value": pt[k], "lo": lo, "hi": hi, "n_speakers": ns})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    # 모델: 모드별 출력 shape, attention 가중치 합 = 1, 층 가중치 합 = 1
    a, t = torch.randn(4, 25, 1024), torch.randn(4, 768)
    for m in MODES:
        model = EmotionClassifier(m, 7).eval()
        logits, w = model(a, t)
        assert logits.shape == (4, 7) and (w is not None) == (m == "attention")
    assert torch.allclose(w.sum(1), torch.ones(4))
    assert torch.isclose(model.layer_weights().sum(), torch.tensor(1.0))

    # 학습: 레이블이 음성·텍스트에 들어 있는 쉬운 데이터 → 학습되고 best 가중치로 복원
    rng = np.random.default_rng(0)
    y = torch.tensor(rng.integers(0, 3, 600))
    audio = torch.randn(600, 25, 1024).half()
    audio[:, :, :3] += 3 * F.one_hot(y, 3).half()[:, None]
    text = torch.randn(600, 768).half()
    text[:, :3] += 6 * F.one_hot(y, 3).half()
    tr, va = (audio[:400], text[:400], y[:400]), (audio[400:], text[400:], y[400:])
    for m in MODES:
        model, f1, hist = train_model(m, tr, va, 3, seed=0, device="cpu", max_epochs=8, patience=3, batch_size=32)
        assert f1 == max(hist) > 0.8, (m, hist)
        assert abs(macro_f1(va[2].numpy(), predict(model, *va[:2], "cpu")[0].argmax(1), 3) - f1) < 1e-9
    p, w = predict(model, *va[:2], "cpu")
    assert p.shape == (200, 3) and w.shape == (200, 2)

    assert np.allclose(class_weights(np.array([0, 0, 0, 1]), 3), [4 / 9, 4 / 3, 0])

    # seed_summary: 다수결(2:1), 동률(1:1:1)이면 평균 확률 큰 쪽, 균등 확률 엔트로피 = ln C
    P = np.array([[[0.6, 0.3, 0.1], [0.5, 0.4, 0.1]],
                  [[0.2, 0.7, 0.1], [0.1, 0.2, 0.7]],
                  [[0.5, 0.4, 0.1], [1 / 3, 1 / 3, 1 / 3]]])  # (시드 3, 문장 2, 클래스 3)
    pred, mx, ent = seed_summary(P)
    assert pred.tolist() == [0, 2]  # 문장 1: 0이 2표 / 문장 2: 0·2·0 → 0이 2표
    pred, _, _ = seed_summary(P[:, 1:][[0, 1]])  # 문장 2를 시드 0·1만: 0 vs 2 동률 → 평균 확률 (0.3, 0.3, 0.4) → 2
    assert pred.tolist() == [2]
    assert np.isclose(mx[0], (0.6 + 0.7 + 0.5) / 3) and np.isclose(seed_summary(np.full((1, 1, 7), 1 / 7))[2][0], np.log(7))
    yv = np.array([0, 1, 1, 0])
    pa, pt = np.eye(2)[[0, 0, 1, 0]], np.eye(2)[[1, 0, 0, 1]]  # 음성은 3/4, 텍스트는 0/4 정답
    assert best_late_alpha(pa, pt, yv)[0] > 0.5

    # 보정: 잘 보정된 확률 ECE ≈ 0, 과신(logit × 3) → T ≈ 3으로 되돌리고 ECE가 줄며 argmax는 그대로
    z = rng.normal(0, 1.5, (20000, 4))
    p_true = np.exp(z) / np.exp(z).sum(1, keepdims=True)
    yc = np.array([rng.choice(4, p=p) for p in p_true])
    over = temperature_scale(p_true, 1 / 3)
    t_fit = fit_temperature(over, yc)
    assert abs(t_fit - 3) < 0.3 and ece(p_true, yc) < 0.02 < ece(over, yc), (t_fit, ece(p_true, yc), ece(over, yc))
    assert ece(temperature_scale(over, t_fit), yc) < 0.02
    assert (temperature_scale(over, t_fit).argmax(1) == over.argmax(1)).all() and np.allclose(temperature_scale(p_true, 1), p_true)

    # 부트스트랩: 점추정 = 문장 평균, 격차 CI가 점추정을 포함
    df = pd.DataFrame({"region": ["gs"] * 6 + ["cc"] * 4, "speaker_id": list("aabbcc") + list("ddee"),
                       "angry_rate": [1, 1, 1, 0, 0, 0, 0, 0, 1, 0.0]})
    r = speaker_bootstrap(df, ["angry_rate"], n_boot=200).set_index("group")
    assert np.isclose(r.loc["gs", "value"], 0.5) and np.isclose(r.loc["gap", "value"], 0.25)
    assert r.loc["gap", "lo"] <= 0.25 <= r.loc["gap", "hi"] and r.loc["gs", "n_speakers"] == 3
    assert speaker_bootstrap(df[df.region == "gs"], ["angry_rate"]).set_index("group").loc["gap", "value"] != 0  # NaN
    print("ok")
