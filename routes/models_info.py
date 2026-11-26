"""
Models, Benchmarks, Speaker Evaluation & Samples Routes.
"""

import os
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from backend.services.ml_service import ml_service

router = APIRouter()


@router.get("/models")
async def get_models_info():
    """Return available trained models, classes, and genuine test set metrics."""
    return {
        "ready": ml_service.is_ready(),
        "missing_artifacts": ml_service.missing_artifacts,
        "emotion_classes": ml_service.cnn_classes,
        "models": [
            {
                "id": "ensemble",
                "name": "Ensemble (SVM + RF + CNN)",
                "type": "Multi-Model Softmax Voting",
                "description": "Combines acoustic tabular classifiers with deep spectrogram CNN predictions."
            },
            {
                "id": "svm",
                "name": "Support Vector Machine (SVM)",
                "type": "Classical ML (RBF Kernel)",
                "loaded": ml_service.svm_model is not None,
                "input_features": "128 tabular acoustic features (MFCC, Pitch, RMS, ZCR, Spectral)"
            },
            {
                "id": "random_forest",
                "name": "Random Forest Classifier",
                "type": "Classical ML (150 Trees)",
                "loaded": ml_service.rf_model is not None,
                "input_features": "128 tabular acoustic features"
            },
            {
                "id": "cnn",
                "name": "PyTorch 2D CNN",
                "type": "Deep Learning (4 Conv Blocks)",
                "loaded": ml_service.cnn_model is not None,
                "input_features": "2D Log Mel Spectrogram (1 x 128 x 94)"
            }
        ],
        "metrics": ml_service.metrics
    }


@router.get("/speaker-eval")
async def get_speaker_evaluation():
    """Return genuine speaker-independent vs speaker-dependent evaluation results."""
    if ml_service.speaker_eval is None:
        raise HTTPException(status_code=404, detail="Speaker evaluation results not found.")
    return ml_service.speaker_eval


@router.get("/samples")
async def list_samples():
    """List authentic RAVDESS sample audio clips available for immediate testing."""
    samples_dir = ml_service.samples_dir
    if not samples_dir.exists():
        return {"samples": []}

    samples = []
    for f in sorted(samples_dir.glob("*.wav")):
        name_parts = f.stem.split("_")
        emotion = name_parts[0] if len(name_parts) > 0 else "unknown"
        gender = name_parts[1] if len(name_parts) > 1 else "unknown"
        actor = name_parts[2] if len(name_parts) > 2 else "unknown"
        samples.append({
            "filename": f.name,
            "emotion": emotion,
            "gender": gender,
            "actor": actor,
            "size_kb": round(f.stat().st_size / 1024, 1)
        })
    return {"samples": samples}


@router.get("/samples/{filename}")
async def get_sample_audio(filename: str):
    """Stream an authentic sample WAV file for browser audio playback."""
    safe_name = os.path.basename(filename)
    sample_path = ml_service.samples_dir / safe_name
    if not sample_path.exists():
        raise HTTPException(status_code=404, detail=f"Sample '{safe_name}' not found.")
    return FileResponse(str(sample_path), media_type="audio/wav", filename=safe_name)
