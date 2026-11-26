FROM python:3.10-slim

WORKDIR /app

# Install libsndfile1 for soundfile/librosa audio decoding
RUN apt-get update && apt-get install -y --no-install-recommends \
    libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

COPY backend/requirements.txt /app/backend/requirements.txt
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r /app/backend/requirements.txt

# Copy backend and ML source + trained models
COPY backend /app/backend
COPY speech_emotion_recognition/src /app/speech_emotion_recognition/src
COPY speech_emotion_recognition/models /app/speech_emotion_recognition/models
COPY speech_emotion_recognition/data/samples /app/speech_emotion_recognition/data/samples

EXPOSE 8000

CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
