"""
Prediction API Route: POST /api/predict
"""

import os
import tempfile
from fastapi import APIRouter, UploadFile, File, Form, HTTPException
from typing import Optional

from backend.services.ml_service import ml_service

router = APIRouter()

ALLOWED_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".webm"}


@router.post("/predict")
async def predict_emotion(
    file: Optional[UploadFile] = File(None),
    sample_name: Optional[str] = Form(None)
):
    """
    Accept an uploaded audio file OR a preset sample filename.
    Preprocesses audio, extracts acoustic features & Mel spectrogram,
    runs SVM, Random Forest, PyTorch CNN, Ensemble predictions, and wellbeing analysis.
    """
    audio_bytes = None
    filename = "audio.wav"
    temp_path = None

    try:
        if file is not None:
            filename = file.filename or "uploaded_audio.wav"
            ext = os.path.splitext(filename)[1].lower()
            if ext and ext not in ALLOWED_EXTENSIONS:
                raise HTTPException(
                    status_code=400,
                    detail=f"Unsupported audio format '{ext}'. Supported: {', '.join(sorted(ALLOWED_EXTENSIONS))}"
                )
            audio_bytes = await file.read()

        elif sample_name:
            safe_name = os.path.basename(sample_name)
            sample_path = ml_service.samples_dir / safe_name
            if not sample_path.exists():
                raise HTTPException(status_code=404, detail=f"Sample audio '{safe_name}' not found.")
            filename = safe_name
            with open(sample_path, "rb") as f:
                audio_bytes = f.read()
        else:
            raise HTTPException(status_code=400, detail="Please provide either an audio file or a sample_name.")

        result = ml_service.predict(audio_bytes, filename)
        return result

    except HTTPException:
        raise
    except ValueError as ve:
        raise HTTPException(status_code=422, detail=str(ve))
    except RuntimeError as re_err:
        raise HTTPException(status_code=503, detail=str(re_err))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")
    finally:
        if temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except OSError:
                pass
