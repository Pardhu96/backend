"""
Machine Learning Service for Speech Emotion & Wellbeing Signal Recognition.
Loads trained models once into memory, validates audio inputs, preserves exact
preprocessing and feature extraction logic, and executes real inference.
"""

import os
import sys
import json
import numpy as np
from pathlib import Path
from typing import Dict, Any, Optional, List

# Resolve paths relative to repository root
BACKEND_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = BACKEND_DIR.parent
SER_DIR = REPO_ROOT / "speech_emotion_recognition"

if str(SER_DIR) not in sys.path:
    sys.path.insert(0, str(SER_DIR))

from speech_emotion_recognition.src.audio_processing import (
    load_audio,
    preprocess_audio
)
from src.feature_extraction import (
    extract_all_tabular_features,
    extract_mel_spectrogram
)
from src.models_tabular import load_pipeline, predict_single_sample
from src.models_cnn import load_cnn, predict_single_spectrogram
from src.evaluator import load_metrics
from src.speaker_eval import load_speaker_eval_results
from backend.services.wellbeing import compute_wellbeing_signals


class MLService:
    """Singleton container for trained ML models and evaluation artifacts."""

    def __init__(self):
        self.models_dir = SER_DIR / "models"
        self.samples_dir = SER_DIR / "data" / "samples"
        self.manifest_path = SER_DIR / "data" / "dataset_manifest.csv"

        self.svm_model = None
        self.rf_model = None
        self.cnn_model = None
        self.cnn_classes: List[str] = []
        self.metrics: Optional[Dict[str, Any]] = None
        self.speaker_eval: Optional[Dict[str, Any]] = None
        self.missing_artifacts: List[str] = []

        self.load_all()

    def load_all(self):
        """Load all trained models and evaluation JSONs into memory."""
        self.missing_artifacts = []

        svm_path = self.models_dir / "svm_model.joblib"
        if svm_path.exists():
            self.svm_model = load_pipeline(str(svm_path))
        else:
            self.missing_artifacts.append("svm_model.joblib")

        rf_path = self.models_dir / "rf_model.joblib"
        if rf_path.exists():
            self.rf_model = load_pipeline(str(rf_path))
        else:
            self.missing_artifacts.append("rf_model.joblib")

        cnn_path = self.models_dir / "cnn_model.pt"
        if cnn_path.exists():
            self.cnn_model, self.cnn_classes = load_cnn(str(cnn_path), device="cpu")
        else:
            self.missing_artifacts.append("cnn_model.pt")

        metrics_path = self.models_dir / "metrics.json"
        if metrics_path.exists():
            self.metrics = load_metrics(str(metrics_path))
        else:
            self.missing_artifacts.append("metrics.json")

        speaker_path = self.models_dir / "speaker_eval_results.json"
        if speaker_path.exists():
            self.speaker_eval = load_speaker_eval_results(str(speaker_path))
        else:
            self.missing_artifacts.append("speaker_eval_results.json")

    def is_ready(self) -> bool:
        return (
            self.svm_model is not None
            and self.rf_model is not None
            and self.cnn_model is not None
        )

    def validate_and_preprocess(self, audio_bytes: bytes, filename: str):
        """Validate audio size, format, duration, and signal energy."""
        if not audio_bytes or len(audio_bytes) < 100:
            raise ValueError("Uploaded audio file is empty or corrupted.")

        if len(audio_bytes) > 25 * 1024 * 1024:
            raise ValueError("Audio file exceeds maximum allowed limit (25 MB).")

        # Preprocess via existing pipeline
        y_proc, sr, proc_meta = preprocess_audio(
            audio_bytes,
            target_sr=16000,
            duration_sec=3.0,
            trim=True
        )

        orig_dur = proc_meta.get("original_duration_sec", 0.0)
        if orig_dur < 0.2:
            raise ValueError(f"Audio duration too short ({orig_dur:.2f}s). Minimum required is 0.2s.")

        if proc_meta.get("peak_amplitude", 0.0) < 1e-5:
            raise ValueError("Audio signal appears completely silent.")

        return y_proc, sr, proc_meta

    def predict(self, audio_bytes: bytes, filename: str) -> Dict[str, Any]:
        """Run full preprocessing, feature extraction, ML/CNN inference, and wellbeing analysis."""
        if not self.is_ready():
            raise RuntimeError(
                f"Trained models are missing: {', '.join(self.missing_artifacts)}. "
                "Please run the training script before making predictions."
            )

        y_proc, sr, proc_meta = self.validate_and_preprocess(audio_bytes, filename)

        # Feature extraction
        feat_vec, feat_names, vis_data = extract_all_tabular_features(y_proc, sr)
        mel_spec = extract_mel_spectrogram(y_proc, sr=sr, n_mels=128)

        # Run real predictions on all 3 models
        svm_res = predict_single_sample(self.svm_model, feat_vec, list(self.svm_model.classes_))
        rf_res = predict_single_sample(self.rf_model, feat_vec, list(self.rf_model.classes_))
        cnn_res = predict_single_spectrogram(self.cnn_model, mel_spec, self.cnn_classes, device="cpu")

        # Compute Ensemble (averaged softmax across available models)
        all_emotions = sorted(list(svm_res["probabilities"].keys()))
        ensemble_probs = {}
        for emo in all_emotions:
            p_svm = svm_res["probabilities"].get(emo, 0.0)
            p_rf = rf_res["probabilities"].get(emo, 0.0)
            p_cnn = cnn_res["probabilities"].get(emo, 0.0)
            ensemble_probs[emo] = round((p_svm + p_rf + p_cnn) / 3.0, 6)

        sorted_ensemble = dict(sorted(ensemble_probs.items(), key=lambda x: x[1], reverse=True))
        top_ensemble_emo = list(sorted_ensemble.keys())[0]
        top_ensemble_conf = sorted_ensemble[top_ensemble_emo]

        ensemble_res = {
            "predicted_emotion": top_ensemble_emo,
            "confidence": top_ensemble_conf,
            "probabilities": sorted_ensemble
        }

        # Acoustic scalar summary
        fdict = vis_data["feature_dict"]
        acoustic_summary = {
            "pitch_mean_hz": round(fdict.get("pitch_mean", 0.0), 2),
            "pitch_std_hz": round(fdict.get("pitch_std", 0.0), 2),
            "voicing_fraction": round(fdict.get("voicing_fraction", 0.0), 3),
            "rms_mean": round(fdict.get("rms_mean", 0.0), 4),
            "rms_max": round(fdict.get("rms_max", 0.0), 4),
            "zcr_mean": round(fdict.get("zcr_mean", 0.0), 4),
            "spectral_centroid_hz": round(fdict.get("spectral_centroid_mean", 0.0), 1),
            "spectral_rolloff_hz": round(fdict.get("spectral_rolloff_mean", 0.0), 1),
            "spectral_bandwidth_hz": round(fdict.get("spectral_bandwidth_mean", 0.0), 1),
            "spectral_flatness": round(fdict.get("spectral_flatness_mean", 0.0), 5),
            "mfcc_1_mean": round(fdict.get("mfcc_1_mean", 0.0), 2),
            "mfcc_2_mean": round(fdict.get("mfcc_2_mean", 0.0), 2),
        }

        # Wellbeing Signal Analysis
        wellbeing = compute_wellbeing_signals(
            fdict,
            sorted_ensemble,
            proc_meta.get("original_duration_sec", 0.0)
        )

        return {
            "filename": filename,
            "preprocessing": proc_meta,
            "predictions": {
                "ensemble": ensemble_res,
                "svm": svm_res,
                "random_forest": rf_res,
                "cnn": cnn_res
            },
            "acoustic_summary": acoustic_summary,
            "wellbeing": wellbeing
        }

    def extract_visual_features(self, audio_bytes: bytes, filename: str) -> Dict[str, Any]:
        """Extract time-series curves and 2D matrices formatted for frontend Recharts & heatmaps."""
        y_proc, sr, proc_meta = self.validate_and_preprocess(audio_bytes, filename)
        _, _, vis_data = extract_all_tabular_features(y_proc, sr)
        mel_spec = extract_mel_spectrogram(y_proc, sr=sr, n_mels=128)

        # Downsample waveform to ~250 points for smooth Recharts plotting
        total_samples = len(y_proc)
        step = max(1, total_samples // 250)
        waveform_points = [
            {
                "time": round(float(i / sr), 3),
                "amplitude": round(float(y_proc[i]), 4)
            }
            for i in range(0, total_samples, step)
        ]

        # Frame-level curves (94 frames for 3.0s audio)
        rms_curve = vis_data["rms_curve"]
        zcr_curve = vis_data["zcr_curve"]
        pitch_contour = vis_data["pitch_contour"]
        pitch_times = vis_data["pitch_times"]
        spec_curves = vis_data["spectral_curves"]

        frame_series = []
        num_frames = len(rms_curve)
        for i in range(num_frames):
            t = round(float(pitch_times[i]) if i < len(pitch_times) else (i * 3.0 / num_frames), 3)
            f0_val = float(pitch_contour[i]) if i < len(pitch_contour) else 0.0
            # Filter out unvoiced outliers for clean plotting
            pitch_valid = round(f0_val, 1) if (65.0 <= f0_val <= 400.0) else None

            frame_series.append({
                "time": t,
                "rms": round(float(rms_curve[i]), 4),
                "zcr": round(float(zcr_curve[i]), 4),
                "pitch_hz": pitch_valid,
                "spectral_centroid": round(float(spec_curves["spectral_centroid"][i]), 1),
                "spectral_rolloff": round(float(spec_curves["spectral_rolloff"][i]), 1)
            })

        # Mel Spectrogram (downsample frequency bins from 128 -> 32 for fast lightweight JSON heatmap)
        mel_downsampled = mel_spec[::4, ::2]  # (32, 47)
        mel_matrix = [[round(float(v), 2) for v in row] for row in mel_downsampled]

        # MFCC (20 coefficients, downsample time frames by 2 -> (20, 47))
        mfcc_downsampled = vis_data["mfcc_matrix"][:, ::2]
        mfcc_matrix = [[round(float(v), 2) for v in row] for row in mfcc_downsampled]

        return {
            "filename": filename,
            "preprocessing": proc_meta,
            "waveform": waveform_points,
            "frame_series": frame_series,
            "mel_spectrogram": mel_matrix,
            "mfcc_matrix": mfcc_matrix
        }


# Global singleton instance
ml_service = MLService()
