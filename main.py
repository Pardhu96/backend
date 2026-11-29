"""FastAPI application entrypoint for Speech Emotion & Wellbeing Signal Recognition."""

import os
import sys
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

# The backend repository itself is the application root on Render.
BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from services.ml_service import ml_service
from routes import predict, features, models_info

app = FastAPI(
    title="Speech Emotion & Wellbeing Signal Recognition API",
    description=(
        "REST API serving SVM, Random Forest, and PyTorch "
        "Mel-Spectrogram CNN models for emotion and acoustic wellbeing signal analysis."
    ),
    version="2.0.0",
)

# Set ALLOWED_ORIGINS to your Vercel URL (comma-separated for multiple origins).
allowed_origins_env = os.getenv("ALLOWED_ORIGINS", "*")
allowed_origins = (
    [origin.strip() for origin in allowed_origins_env.split(",") if origin.strip()]
    if allowed_origins_env != "*"
    else ["*"]
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(predict.router, prefix="/api", tags=["Prediction"])
app.include_router(features.router, prefix="/api", tags=["Feature Extraction"])
app.include_router(models_info.router, prefix="/api", tags=["Models & Evaluation"])


@app.get("/api/health", tags=["Health"])
async def health_check():
    return {
        "status": "healthy" if ml_service.is_ready() else "degraded",
        "models_loaded": {
            "svm": ml_service.svm_model is not None,
            "random_forest": ml_service.rf_model is not None,
            "cnn": ml_service.cnn_model is not None,
        },
        "missing_artifacts": ml_service.missing_artifacts,
        "emotion_classes": ml_service.cnn_classes,
    }


@app.get("/", tags=["Root"])
async def root():
    return {
        "message": "Speech Emotion & Wellbeing Signal Recognition API is running.",
        "docs_url": "/docs",
        "health_url": "/api/health",
    }
