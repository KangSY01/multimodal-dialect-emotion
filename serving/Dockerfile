# 빌드(레포 루트에서): docker build -f serving/Dockerfile -t mmde-serving:latest .
FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

ENV PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1 HF_HOME=/opt/hf
WORKDIR /app

RUN pip install torch --index-url https://download.pytorch.org/whl/cpu
COPY serving/requirements.txt serving/
RUN pip install -r serving/requirements.txt

# 인코더·whisper 가중치를 이미지에 포함 (json의 embedding 설정 기준). app.py·가중치가 바뀌어도 이 층은 캐시됨
COPY serving/models/*.json serving/models/
RUN python -c "import json; \
from transformers import AutoModel, AutoTokenizer; from faster_whisper import WhisperModel; \
e = json.load(open('serving/models/attention.json', encoding='utf-8'))['embedding']; \
AutoModel.from_pretrained(e['audio_model']); AutoModel.from_pretrained(e['text_model']); \
AutoTokenizer.from_pretrained(e['text_model']); WhisperModel('small', device='cpu', compute_type='int8')"
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

# 앱 레이어: 여기부터만 자주 바뀜 → 코드·페이지·예시만 고쳐 재빌드하면 위 무거운 층은 캐시 사용
COPY src/ src/
COPY serving/ serving/

EXPOSE 8000
CMD ["uvicorn", "serving.app:app", "--host", "0.0.0.0", "--port", "8000"]
