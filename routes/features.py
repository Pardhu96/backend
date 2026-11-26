"""
Feature Extraction API Route: POST /api/features
"""

import os
from fastapi import APIRouter, UploadFile, File, Form, HTTPException
from typing import Optional

from backend.services.ml_service import ml_service

router = APIRouter()


@router.post("/features")
async def extract_features(
    file: Optional[UploadFile] = File(None),
    sample_name: Optional[str] = Form(None)
):
    """
    Extract waveform, Pitch (F0), RMS Energy, ZCR, Spectral Centroid & Rolloff,
    MFCC heatmap, and Log Mel Spectrogram for frontend visualization.
    """
    audio_bytes = None
    filename = "audio.wav"

    try:
        if file is not None:
            filename = file.filename or "uploaded_audio.wav"
            audio_bytes = await file.read()
        elif sample_name:
            safe_name = os.path.basename(sample_name)
            sample_path = ml_service.samples_dir / safe_name
            if not sample_path.exists():
                raise HTTPException(status_code=404, detail=f"Sample '{safe_name}' not found.")
            filename = safe_name
            with open(sample_path, "rb") as f:
                audio_bytes = f.read()
        else:
            raise HTTPException(status_code=400, detail="Please provide either an audio file or a sample_name.")

        features_payload = ml_service.extract_visual_features(audio_bytes, filename)
        return features_payload

    except HTTPException:
        raise
    except ValueError as ve:
        raise HTTPException(status_code=422, detail=str(ve))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Feature extraction error: {str(e)}")
