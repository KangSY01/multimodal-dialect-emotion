# multimodal-dialect-emotion

방언 화자에 대한 음성 감정 인식 편향과, 텍스트(STT)를 결합한 멀티모달 보정 효과를 검증하는 개인 프로젝트.

## 개요

- **질문**: 일반 화자 데이터로 학습한 음성 감정 인식 모델이 경상도 화자의 *감정 없는* 발화를 분노·부정으로 오인식하는가? 텍스트(STT)를 결합하면 이 오인식이 줄어드는가?
- **학습**: AI Hub「감정 분류를 위한 대화 음성 데이터셋」5차년도_2차 (7감정: happiness, angry, disgust, fear, neutral, sadness, surprise / 48kHz)
- **평가**: AI Hub「중·노년층 한국어 방언 데이터」2인발화
  - 경상도: 강원·경상 세트
  - 충청도(비교군): 충청·전라·제주 세트
  - 감정 태그(긍정/부정/양립/무관) 중 **무관** 발화를 "감정 없는 발화"로 보고 오인식률을 비교
- **환경**: 학습·실험은 Google Colab(T4), 서빙은 로컬(FastAPI + Docker + k8s)

## 폴더 구조

```
notebooks/        Colab 노트북
  00_download.ipynb   Drive의 원본 zip → Colab 로컬 압축 해제 (CPU 런타임)
  02_preprocess.ipynb 방언 문장 표·평가셋·감정 데이터 분할 (CPU 런타임)
  03_embed.ipynb      고정 인코더(XLS-R·KLUE-RoBERTa) 임베딩 추출 → npz (T4 GPU)
  04_train_eval.ipynb 분류기 5종 학습, 감정 test·방언 오인식(지역 격차·억양) 분석 (GPU 있으면 사용)
  05_robustness.ipynb F0 범위 효과의 강건성 (길이·성별·지역·내용 통제 회귀, 길이 층화) (CPU)
  06_extra_analysis.ipynb 보고서용 추가 분석 (7감정 예측 분포·화남 오인식 이동·과신·클래스별 F1·층 가중치) (CPU)
  07_sota_baseline.ipynb SOTA(emotion2vec+ large, zero-shot)와 비교: 감정 test·방언 오인식·F0 회귀 (T4 GPU)
  08_report_extra.ipynb  보고서용 보완 분석: 방언 실제 감정 태그 문장 평가·temperature scaling·report_facts.md 생성 (T4 GPU)
src/              노트북 공용 파이썬 모듈 (data.py: 로딩·전처리·샘플 배분, embed.py: 임베딩 추출, models.py: 분류기·학습·부트스트랩·확률 보정, sota.py: emotion2vec+ 예측·클래스 매핑)
serving/          로컬 서빙 (FastAPI app.py, Dockerfile, k8s.yaml, README.md)
tests/            서빙 API 테스트 (pytest)
reports/figures/  탐색·실험 그래프
```

## Colab 실행 순서

1. 저장소는 각 노트북 맨 위 준비 셀이 Colab 로컬 `/content/repo`에 clone(있으면 pull)합니다. 데이터·결과는 Drive에 둡니다
   ```
   /content/drive/MyDrive/mmdl/data/raw         ← 원본 zip
   /content/drive/MyDrive/mmdl/processed        ← 전처리 결과 (emb/ = 임베딩)
   /content/drive/MyDrive/mmdl/figures          ← 그래프
   /content/drive/MyDrive/mmdl/results          ← 결과표 csv
   /content/drive/MyDrive/mmdl/models           ← 서빙용 분류기 가중치
   ```
2. AI Hub 웹사이트에서 세 데이터셋 이용 신청·승인 후 파일 다운로드
3. 압축을 풀지 말고 zip 그대로 Drive raw 폴더에 업로드
   ```
   raw/dialect_gs/  gs_wav.zip, gs_label.zip
   raw/dialect_cc/  cc_wav.zip, cc_label.zip
   raw/emotion/     emotion.zip, emotion.csv
   ```
4. `notebooks/00_download.ipynb` — **CPU 런타임**. Colab 로컬(`/content/data`)에 압축 해제. 로컬은 세션이 끝나면 지워지므로 세션마다 다시 실행
5. `notebooks/02_preprocess.ipynb` — **CPU 런타임**. `dialect_all.csv`, `eval_matched.csv`(메인)·`eval_full.csv`(보조), `emotion_meta.csv`, 평가셋 문장 wav(`segments/`)를 processed 폴더에 저장
6. `notebooks/03_embed.ipynb` — **T4 GPU 런타임**. 감정 데이터·평가셋 임베딩을 `processed/emb/*.npz`로 저장 (끊기면 다시 실행, 2000개 청크 단위로 이어서)
7. `notebooks/04_train_eval.ipynb` — GPU 권장. 분류기 학습, 결과표(`results/`)·그림(`figures/`)·서빙용 가중치(`models/`), 문장 단위 예측표(`results/dialect_sentence_preds.csv`, 7감정 확률 포함)·클래스별 F1·test 확신도·층 가중치 저장
8. `notebooks/05_robustness.ipynb` — **CPU 런타임**. 04의 문장 예측표로 회귀·층화 분석, `results/robustness_*.csv`·`figures/robustness_*.png`와 결론 후보 문장 출력
9. `notebooks/06_extra_analysis.ipynb` — **CPU 런타임**. 04의 결과표(7감정 확률·test 확신도·클래스별 F1·층 가중치)로 추가 분석, `results/extra_*.csv`·`figures/extra_*.png`와 결론 후보 문장 출력
10. `notebooks/07_sota_baseline.ipynb` — **T4 GPU 런타임**. FunASR로 emotion2vec+ large를 추가 학습 없이 실행(예측 확률은 `processed/sota_chunks/`에 청크 저장, 이어서 실행), 04·05와 같은 기준으로 감정 test·방언 오인식(화자 부트스트랩)·F0 회귀를 비교해 `results/sota_*.csv`·`figures/sota_*.png`와 결론 후보 문장 출력
11. `notebooks/08_report_extra.ipynb` — **T4 GPU 런타임**. 방언의 감정 태그(무관 외) 문장을 지역별 최대 1,000개 뽑아 02·03과 같은 방식으로 문장 wav·임베딩을 만들고, 분류기 5종(시드별 가중치 `models/seeds/`, 없으면 04 설정으로 학습·저장)·emotion2vec+로 태그별 재현율·화남 예측 비율(화자 부트스트랩)을 계산, 모델별 temperature scaling 전후 ECE·과신 오답 비율을 비교하고, 04~07 결과와 함께 `reports/report_facts.md`·`results/report_*.csv`·`figures/report_*.png`로 정리

(선택 사항) 웹 대신 AI Hub API(aihubshell)로 받으려면 00 노트북 맨 아래 섹션을 사용하세요.

경로는 각 노트북 맨 위 **설정 셀**에서 한 번에 바꿀 수 있습니다.

## 로컬 서빙

FastAPI(STT → 임베딩 → audio_only·attention 분류, 데모 페이지) + Docker + Docker Desktop 내장 Kubernetes. CPU 전용.

```powershell
docker build -f serving/Dockerfile -t mmde-serving:latest .
docker run --rm -p 8000:8000 mmde-serving:latest   # http://localhost:8000
kubectl apply -f serving/k8s.yaml                  # http://localhost:30800
```

자세한 실행·스케일·문제 해결은 [serving/README.md](serving/README.md).

## 데이터 출처 및 주의

- 데이터 출처: [AI Hub](https://www.aihub.or.kr)
  - 감정 분류를 위한 대화 음성 데이터셋
  - 중·노년층 한국어 방언 데이터 (강원도·경상도 / 충청도·전라도·제주도)
- **데이터는 이 저장소에 포함하지 않습니다.** AI Hub 이용약관상 재배포가 금지되어 있으며, 각자 AI Hub에서 신청·다운로드해야 합니다.
- `.gitignore`로 `data/`, `*.wav`, `*.zip` 등을 제외하지만, **노트북 출력에도 전사 텍스트 원문이 남습니다.** 커밋 전에 Colab에서 *수정 → 모든 출력 지우기* 후 저장하세요.
