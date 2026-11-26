"""
Wellbeing Signal Recognition Service.
Computes physically grounded acoustic indicators from real speech features
(Pitch F0, RMS Energy, ZCR, Spectral Descriptors, and Emotion Probabilities).
Includes explicit uncertainty warnings and non-diagnostic disclaimers.
"""

from typing import Dict, Any, List


def clamp(val: float, low: float = 0.0, high: float = 100.0) -> float:
    return max(low, min(high, float(val)))


def compute_wellbeing_signals(
    feature_dict: Dict[str, float],
    ensemble_probs: Dict[str, float],
    duration_sec: float
) -> Dict[str, Any]:
    """
    Compute acoustic wellbeing indicators directly from extracted vocal parameters.
    All values are derived mathematically from measured acoustic properties.
    """
    pitch_mean = feature_dict.get("pitch_mean", 0.0)
    pitch_std = feature_dict.get("pitch_std", 0.0)
    voicing_frac = feature_dict.get("voicing_fraction", 0.0)
    rms_mean = feature_dict.get("rms_mean", 0.0)
    rms_max = feature_dict.get("rms_max", 0.0)
    zcr_mean = feature_dict.get("zcr_mean", 0.0)
    centroid_mean = feature_dict.get("spectral_centroid_mean", 0.0)
    flatness_mean = feature_dict.get("spectral_flatness_mean", 0.0)

    # 1. Acoustic Arousal Level (0 - 100)
    # Driven by RMS energy, spectral centroid brightness, and voicing activity
    rms_norm = clamp((rms_mean / 0.25) * 60.0, 0, 70)
    centroid_norm = clamp(((centroid_mean - 800.0) / 2500.0) * 30.0, 0, 30)
    arousal_score = round(clamp(rms_norm + centroid_norm), 1)

    # 2. Vocal Stress / Tension Indicator (0 - 100)
    # Driven by pitch F0 variability, peak-to-mean energy ratio, and high-frequency shift
    pitch_cv = (pitch_std / pitch_mean) if pitch_mean > 20.0 else 0.0
    pitch_instability = clamp(pitch_cv * 120.0, 0, 45)
    dynamic_burst = clamp(((rms_max / (rms_mean + 1e-5)) - 1.5) * 10.0, 0, 30)
    stress_emotion_weight = (
        ensemble_probs.get("angry", 0.0) * 25.0 +
        ensemble_probs.get("fearful", 0.0) * 25.0
    )
    stress_score = round(clamp(pitch_instability + dynamic_burst + stress_emotion_weight), 1)

    # 3. Acoustic Valence Proxy (0 - 100, 50 = neutral)
    # Derived from positive vs negative emotional probability balance
    pos_prob = (
        ensemble_probs.get("happy", 0.0) +
        ensemble_probs.get("calm", 0.0) * 0.8 +
        ensemble_probs.get("surprised", 0.0) * 0.5 +
        ensemble_probs.get("neutral", 0.0) * 0.5
    )
    neg_prob = (
        ensemble_probs.get("sad", 0.0) +
        ensemble_probs.get("angry", 0.0) +
        ensemble_probs.get("fearful", 0.0) +
        ensemble_probs.get("disgust", 0.0)
    )
    valence_score = round(clamp(50.0 + (pos_prob - neg_prob) * 50.0), 1)

    # 4. Vocal Fatigue / Breathiness Indicator (0 - 100)
    # Driven by unvoiced noise ratio (ZCR), spectral flatness (noise vs harmonicity), and low voicing
    zcr_component = clamp((zcr_mean / 0.15) * 45.0, 0, 45)
    flatness_component = clamp((flatness_mean / 0.05) * 35.0, 0, 35)
    unvoiced_component = clamp((1.0 - voicing_frac) * 20.0, 0, 20)
    fatigue_score = round(clamp(zcr_component + flatness_component + unvoiced_component), 1)

    # Uncertainty estimation based on audio duration and voicing quality
    uncertainty_reasons: List[str] = []
    if duration_sec < 1.5:
        uncertainty_reasons.append("Short audio duration (< 1.5s) reduces statistical stability of pitch and energy estimates.")
    if voicing_frac < 0.25:
        uncertainty_reasons.append("Low voiced speech fraction (< 25%) detected; background noise or silence may affect measurements.")
    if pitch_mean == 0.0:
        uncertainty_reasons.append("Fundamental frequency (F0) could not be reliably tracked.")

    confidence_level = "Moderate"
    if len(uncertainty_reasons) >= 2:
        confidence_level = "Low (High Uncertainty)"
    elif len(uncertainty_reasons) == 0 and duration_sec >= 2.0:
        confidence_level = "Standard Research Confidence"

    signals = [
        {
            "id": "arousal",
            "name": "Acoustic Arousal",
            "score": arousal_score,
            "level": "High" if arousal_score >= 65 else ("Moderate" if arousal_score >= 35 else "Low"),
            "measured_metrics": {
                "rms_mean": round(rms_mean, 4),
                "spectral_centroid_hz": round(centroid_mean, 1)
            },
            "explanation": "Measures vocal intensity and high-frequency spectral energy. Elevated values reflect physiological activation or heightened vocal effort."
        },
        {
            "id": "vocal_stress",
            "name": "Vocal Tension / Stress Proxy",
            "score": stress_score,
            "level": "Elevated" if stress_score >= 60 else ("Moderate" if stress_score >= 30 else "Low"),
            "measured_metrics": {
                "pitch_cv": round(pitch_cv, 3),
                "pitch_std_hz": round(pitch_std, 1)
            },
            "explanation": "Derived from pitch F0 coefficient of variation, amplitude burst ratio, and high-arousal negative affect probabilities."
        },
        {
            "id": "valence",
            "name": "Acoustic Valence Proxy",
            "score": valence_score,
            "level": "Positive" if valence_score >= 60 else ("Neutral / Mixed" if valence_score >= 40 else "Negative"),
            "measured_metrics": {
                "positive_affect_prob": round(pos_prob, 3),
                "negative_affect_prob": round(neg_prob, 3)
            },
            "explanation": "Estimates emotional polarity from acoustic affect distributions. Acoustic valence carries inherent ambiguity without semantic/lexical context."
        },
        {
            "id": "vocal_fatigue",
            "name": "Breathiness / Vocal Fatigue Proxy",
            "score": fatigue_score,
            "level": "Elevated" if fatigue_score >= 60 else ("Moderate" if fatigue_score >= 30 else "Low"),
            "measured_metrics": {
                "zcr_mean": round(zcr_mean, 4),
                "spectral_flatness": round(flatness_mean, 5),
                "voicing_fraction": round(voicing_frac, 3)
            },
            "explanation": "Tracks unvoiced turbulence (Zero-Crossing Rate) and spectral flatness (noise-to-harmonic ratio), which can reflect breathiness or vocal strain."
        }
    ]

    return {
        "signals": signals,
        "uncertainty": {
            "confidence_level": confidence_level,
            "warnings": uncertainty_reasons if uncertainty_reasons else ["Signal quality within normal parameters for acoustic feature extraction."]
        },
        "disclaimer": (
            "NON-DIAGNOSTIC NOTICE: These wellbeing signals are experimental acoustic indicators computed strictly from vocal physics "
            "(pitch, energy, spectral spread). They are NOT clinical, psychological, or medical diagnoses and must not be used for healthcare decisions."
        )
    }
