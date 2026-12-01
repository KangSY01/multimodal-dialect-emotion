# 로컬 서빙 (FastAPI + Docker + Kubernetes)

Windows PowerShell + Docker Desktop(내장 Kubernetes, context `docker-desktop`) 기준이에요. GPU 없이 CPU로만 돌아요.

| 엔드포인트 | 설명 |
|---|---|
| `GET /` | 발표용 데모 페이지 (`serving/static/`): 예시 버튼·드래그 앤 드롭 → 음성만 vs 음성+내용 7감정 비교, 억양 변화폭 게이지, 모달 가중치 |
| `GET /examples` | `serving/examples/*.wav` 이름 목록 (예시 버튼) |
| `GET /examples/{name}` | 예시 wav 파일 |
| `GET /health` | 모델 로딩이 끝나면 200 (로딩 중엔 응답 없음 또는 503) |
| `POST /predict` | multipart `audio`(wav/mp3/m4a, 30초·20MB 이하), 선택 `text`. text가 없으면 STT(faster-whisper small) 결과 사용 |

`/predict` 응답 예:

```json
{"stt_text": "밥 뭇나", "used_text": "밥 뭇나", "duration": 2.1, "f0_range_st": 7.83,
 "audio_only": {"label": "angry", "probs": {"angry": 0.61, "...": 0.0}},
 "attention": {"label": "neutral", "probs": {"...": 0.0}, "modal_weights": {"audio": 0.35, "text": 0.65}},
 "timing_sec": {"stt": 2.4, "f0": 0.6, "embed": 1.9, "classify": 0.01, "total": 5.0}}
```

- `text`를 주면 STT는 건너뛰고 `stt_text`는 `null`이에요
- `f0_range_st`: librosa pyin F0의 5~95 백분위 범위(반음). 학습 때와 같은 `src.data.f0_stats`로 계산하고, 유성음이 없으면 `null`이에요
- 인코더에는 앞 10초만 들어가요 (`models/*.json`의 `embedding.max_sec`, 학습과 같아요)

## 0. 준비

- `serving/models/`에 `audio_only.pt/.json`, `attention.pt/.json` (04 노트북 결과, Drive `mmdl/models/`). git에는 올리지 않아요
- Docker Desktop → Settings → Resources에서 메모리 **8GB 이상** 권장 (WSL2 백엔드면 `%UserProfile%\.wslconfig`의 `memory`)
- 모든 명령은 **레포 루트**에서 실행해요
- 데모 예시: `serving/examples/`에 wav를 넣으면 파일 이름(확장자 빼고 `_`는 공백)이 버튼이 돼요. 예: `경상_화남오인.wav` → "경상 화남오인". AI Hub 데이터라 git에는 올리지 않고(`.gitignore`) Docker 이미지에만 들어가요. 바꾼 뒤엔 아래 build → `rollout restart`

## 1. Docker로 실행

```powershell
docker build -f serving/Dockerfile -t mmde-serving:latest .   # 처음엔 인코더·whisper 다운로드로 10~20분, 이미지 약 5GB
docker run --rm -p 8000:8000 mmde-serving:latest              # "Application startup complete"가 뜰 때까지 1~2분
```

브라우저에서 http://localhost:8000 을 열고 예시 버튼을 누르거나 음성 파일을 끌어다 놓으세요. 고른 음성은 바로 재생되고, 듣는 동안 분석해요. 발표·녹화 때는 **F11(전체 화면)**로 1280x720 안에 결과가 다 들어와요 ([demo_screenshot.png](demo_screenshot.png)).

코드·페이지·예시만 바꿨다면 재빌드는 마지막 `COPY` 층만 다시 만들어 몇 초면 끝나요 (인코더·whisper 층은 캐시). 명령으로 확인하려면:

```powershell
Invoke-RestMethod http://localhost:8000/health
curl.exe -F "audio=@C:\path\to\sample.wav" http://localhost:8000/predict
curl.exe -F "audio=@C:\path\to\sample.wav" -F "text=밥 뭇나" http://localhost:8000/predict
```

(PowerShell 5.1의 `Invoke-RestMethod`는 multipart 업로드를 못 해서 `curl.exe`를 써요. `curl`만 쓰면 PowerShell 별칭이 실행되니 꼭 `.exe`까지 붙이세요.)

테스트(모델을 가짜로 바꿔 응답 형식만 검사):

```powershell
docker run --rm -v "${PWD}:/repo" -w /repo mmde-serving:latest sh -c "pip install -q pytest && python -m pytest tests -q"
```

## 2. Kubernetes(Docker Desktop 내장)에 배포

Docker Desktop → Settings → Kubernetes → **Enable Kubernetes** (kubeadm). 내장 클러스터는 Docker 엔진의 이미지를 그대로 쓰므로 1번에서 빌드한 이미지를 push 없이 바로 써요 (`imagePullPolicy: Never`).

```powershell
kubectl config use-context docker-desktop
kubectl apply -f serving/k8s.yaml
kubectl get pods -w                              # READY 1/1이 되면 Ctrl+C (모델 로딩 1~2분)
kubectl rollout status deployment/mmde-serving
```

http://localhost:30800 접속 (Service NodePort 30800).

이미지를 다시 빌드한 뒤 파드에 반영하려면:

```powershell
kubectl rollout restart deployment/mmde-serving
```

## 3. 스케일 시연

```powershell
kubectl scale deployment/mmde-serving --replicas=2
kubectl get pods -o wide                         # 파드 2개, 두 번째도 1~2분 뒤 READY 1/1
kubectl get endpointslices -l kubernetes.io/service-name=mmde-serving   # Service 뒤에 파드 IP 2개
kubectl scale deployment/mmde-serving --replicas=1
```

파드 하나가 메모리 3Gi를 요청하므로 2개면 6Gi가 필요해요. Docker Desktop 메모리가 모자라면 두 번째 파드가 `Pending`으로 남아요 (아래 문제 해결).

정리: `kubectl delete -f serving/k8s.yaml`

## 4. 문제 해결

**파드가 Ready가 안 될 때** — 먼저 로그와 이벤트를 보세요.

```powershell
kubectl get pods
kubectl logs deployment/mmde-serving             # 모델 로딩 진행·에러
kubectl logs <파드이름> --previous               # 재시작됐다면 직전 컨테이너 로그
kubectl describe pod <파드이름>                  # 맨 아래 Events: 프로브 실패, OOM, 이미지 문제
```

- `Readiness probe failed: connection refused`가 1~2분 보이는 건 정상(로딩 중)이에요
- 로딩이 끝나기 전에 `Liveness probe failed`로 재시작이 반복되면 `k8s.yaml`의 `livenessProbe.initialDelaySeconds`를 늘리세요

**메모리 부족**

- `describe pod`에 `OOMKilled`(Last State) → 컨테이너가 5Gi limit을 넘었어요. `limits.memory`를 올리거나, Docker Desktop 메모리를 늘리세요
- `Pending` + `Insufficient memory` → 노드에 3Gi를 줄 여유가 없어요. Docker Desktop 메모리를 늘리거나 replicas를 줄이세요
- WSL2 백엔드는 `%UserProfile%\.wslconfig`에 아래처럼 쓰고 `wsl --shutdown` 후 Docker Desktop을 다시 시작해요
  ```
  [wsl2]
  memory=10GB
  ```
- `docker run`이 로딩 중 갑자기 종료(exit 137)되는 것도 메모리 부족이에요

**`ports are not available ... 8000`** — Windows가 8000번을 예약했거나 다른 프로그램이 쓰고 있어요. `docker run -p 8080:8000 ...`처럼 바깥 포트만 바꾸고 http://localhost:8080 으로 접속하세요 (쿠버네티스는 30800이라 상관없어요)

**이미지를 못 찾을 때** (`ErrImageNeverPull`)

- `docker images mmde-serving`으로 `latest` 태그가 있는지 확인하고, 없으면 1번의 `docker build`를 다시 하세요
- `kubectl config current-context`가 `docker-desktop`인지 확인하세요
- Docker Desktop Kubernetes를 **kind** 모드로 만들었다면 이미지 저장소가 분리돼 있어요. kubeadm 모드로 다시 만들거나 `kind load docker-image mmde-serving:latest --name desktop`으로 넣어 주세요
