from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import torch

from ml.audio.train_cnn_audio import (
    SimpleAudioCNN,
    audio_to_log_mel,
    get_display_label,
    get_neutral_category,
)
from app.desktop_paths import resource_path

MODEL_PATH = resource_path("ml", "audio", "models", "audio_best_model.pth")

INPUT_SAMPLE_RATE = 44100
BLOCK_SECONDS = 0.10
BLOCK_SIZE = int(INPUT_SAMPLE_RATE * BLOCK_SECONDS)

PRE_ROLL_SECONDS = 1.0
PRE_ROLL_BLOCKS = int(PRE_ROLL_SECONDS / BLOCK_SECONDS)

CALIBRATION_SECONDS = 2.0
START_MULTIPLIER = 3.0
END_MULTIPLIER = 1.6
MIN_ABS_START_RMS = 0.012
MIN_SPEECH_SECONDS = 0.45
END_SILENCE_SECONDS = 0.70
MAX_SEGMENT_SECONDS = 7.0
COOLDOWN_SECONDS = 0.75
CONFIDENCE_THRESHOLD = 0.40
_MODEL_CACHE: dict[Path, dict[str, Any]] = {}


def rms(audio: np.ndarray) -> float:
    if audio.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(audio.astype(np.float32)))))


def load_audio_model(model_path: Path = MODEL_PATH) -> dict[str, Any]:
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")
    cache_key = model_path.resolve()
    if cache_key in _MODEL_CACHE:
        return _MODEL_CACHE[cache_key]

    checkpoint = torch.load(model_path, map_location="cpu")
    classes = checkpoint["classes"]
    model_state = checkpoint["model_state_dict"]
    uses_conv_dropout = checkpoint.get(
        "uses_conv_dropout",
        "features.12.weight" in model_state,
    )
    model = SimpleAudioCNN(
        num_classes=len(classes),
        use_conv_dropout=uses_conv_dropout,
    )
    model.load_state_dict(model_state)
    model.eval()
    _MODEL_CACHE[cache_key] = {
        "model": model,
        "checkpoint": checkpoint,
        "model_path": model_path,
    }
    return _MODEL_CACHE[cache_key]


def predict_audio_array(
    model: Any,
    checkpoint: dict[str, Any],
    audio: np.ndarray,
    input_sr: int,
) -> dict[str, Any]:
    target_sr = int(checkpoint["sample_rate"])
    n_mels = int(checkpoint["n_mels"])
    segment_seconds = float(checkpoint["segment_seconds"])
    target_frames = int(checkpoint["target_frames"])
    classes = checkpoint["classes"]

    label_to_display = checkpoint.get("label_to_display_label", {})
    label_to_category = checkpoint.get("label_to_category", {})

    if input_sr != target_sr:
        audio = librosa.resample(audio.astype(np.float32), orig_sr=input_sr, target_sr=target_sr)

    audio = audio.astype(np.float32)
    audio = audio - np.mean(audio)
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak > 1e-6:
        audio = audio / max(1.0, peak)

    expected_samples = int(round(segment_seconds * target_sr))
    stride_samples = max(1, expected_samples // 2)
    if audio.size <= expected_samples:
        starts = [0]
    else:
        starts = list(range(0, max(1, audio.size - expected_samples + 1), stride_samples))
        last_start = max(0, audio.size - expected_samples)
        if starts[-1] != last_start:
            starts.append(last_start)

    tensors = []
    for start in starts:
        segment = audio[start : start + expected_samples]
        if segment.size < expected_samples:
            segment = np.pad(segment, (0, expected_samples - segment.size))
        elif segment.size > expected_samples:
            segment = segment[:expected_samples]
        spectrogram = audio_to_log_mel(
            audio=segment,
            sample_rate=target_sr,
            n_mels=n_mels,
            target_frames=target_frames,
        )
        tensors.append(torch.from_numpy(spectrogram).unsqueeze(0))

    input_tensor = torch.stack(tensors, dim=0)
    with torch.no_grad():
        logits = model(input_tensor)
        segment_probs = torch.softmax(logits, dim=1).cpu().numpy()

    probabilities = np.mean(segment_probs, axis=0)
    predicted_index = int(np.argmax(probabilities))
    internal_label = str(classes[predicted_index])
    confidence = float(probabilities[predicted_index])

    top_indices = np.argsort(probabilities)[::-1][:3]
    top3 = [
        {"label": str(classes[index]), "probability": float(probabilities[index])}
        for index in top_indices
    ]

    display_label = label_to_display.get(internal_label, get_display_label(internal_label))
    neutral_category = label_to_category.get(internal_label, get_neutral_category(internal_label))

    return {
        "internal_label": internal_label,
        "predicted_class_index": predicted_index,
        "confidence": confidence,
        "display_label": display_label,
        "neutral_category": neutral_category,
        "vocal_response_category": neutral_category,
        "top3": top3,
        "class_scores": [
            {"label": str(classes[index]), "probability": float(probabilities[index])}
            for index in np.argsort(probabilities)[::-1]
        ],
        "segments_used": len(starts),
        "duration_seconds": float(audio.size / target_sr) if target_sr else 0.0,
        "model_type": checkpoint.get("model_type", "cnn_log_mel"),
        "model_sample_rate": target_sr,
        "n_mels": n_mels,
        "segment_seconds": segment_seconds,
        "target_frames": target_frames,
        "aggregation": "vad_segment_average_probability",
    }


def extract_speech_segment_from_audio(
    audio: np.ndarray,
    sample_rate: int,
    *,
    noise_floor: float | None = None,
) -> dict[str, Any]:
    audio = np.asarray(audio, dtype=np.float32)
    block_size = max(1, int(round(sample_rate * BLOCK_SECONDS)))
    blocks = [
        audio[start : start + block_size]
        for start in range(0, audio.size, block_size)
        if audio[start : start + block_size].size
    ]
    if not blocks:
        return _vad_skip("vad_no_audio", "no_audio", 0.0, MIN_ABS_START_RMS, 0.0)

    block_rms = [rms(block) for block in blocks]
    if noise_floor is None:
        calibration_count = min(max(3, int(1.0 / BLOCK_SECONDS)), len(block_rms))
        quietest_blocks = sorted(block_rms)[:calibration_count]
        noise_floor = float(np.median(quietest_blocks))

    start_threshold = max(noise_floor * START_MULTIPLIER, MIN_ABS_START_RMS)
    end_threshold = max(noise_floor * END_MULTIPLIER, noise_floor + 0.002)
    pre_roll_blocks = int(PRE_ROLL_SECONDS / BLOCK_SECONDS)
    end_silence_blocks = int(END_SILENCE_SECONDS / BLOCK_SECONDS)
    max_segment_blocks = int(MAX_SEGMENT_SECONDS / BLOCK_SECONDS)

    rms_history: deque[float] = deque(maxlen=10)
    start_index: int | None = None
    end_index: int | None = None
    silence_count = 0

    for index, current_rms in enumerate(block_rms):
        rms_history.append(current_rms)
        smoothed_rms = float(np.mean(rms_history))
        if start_index is None:
            if smoothed_rms >= start_threshold:
                start_index = max(0, index - pre_roll_blocks)
            continue

        if smoothed_rms < end_threshold:
            silence_count += 1
        else:
            silence_count = 0

        if silence_count >= end_silence_blocks:
            end_index = index + 1
            break
        if index - start_index >= max_segment_blocks:
            end_index = index + 1
            break

    if start_index is None:
        return _vad_skip(
            "vad_no_voice",
            "waiting_for_voice",
            noise_floor,
            start_threshold,
            end_threshold,
        )

    if end_index is None:
        end_index = len(blocks)

    segment = np.concatenate(blocks[start_index:end_index]).astype(np.float32)
    segment_duration = float(segment.size / sample_rate) if sample_rate else 0.0
    if segment_duration < MIN_SPEECH_SECONDS:
        return _vad_skip(
            "vad_segment_too_short",
            "segment_too_short",
            noise_floor,
            start_threshold,
            end_threshold,
            segment_duration,
        )

    return {
        "ok": True,
        "reason": None,
        "vad_state": "speech_segment_ready",
        "audio": segment,
        "sample_rate": sample_rate,
        "noise_floor": round(float(noise_floor), 5),
        "start_threshold": round(float(start_threshold), 5),
        "end_threshold": round(float(end_threshold), 5),
        "segment_duration": round(segment_duration, 3),
        "pre_roll_seconds": PRE_ROLL_SECONDS,
        "start_block": start_index,
        "end_block": end_index,
    }


def analyze_audio_file(
    audio_path: Path,
    *,
    model: Any | None = None,
    checkpoint: dict[str, Any] | None = None,
) -> dict[str, Any]:
    try:
        audio, sample_rate = librosa.load(audio_path, sr=INPUT_SAMPLE_RATE, mono=True)
    except Exception as error:
        return {
            "ok": False,
            "reason": "audio_decode_unavailable",
            "vad_state": "decode_error",
            "noise_floor": 0.0,
            "start_threshold": MIN_ABS_START_RMS,
            "end_threshold": 0.0,
            "segment_duration": 0.0,
            "error_type": type(error).__name__,
        }

    vad_result = extract_speech_segment_from_audio(audio, sample_rate)
    if not vad_result.get("ok"):
        return vad_result

    if model is None or checkpoint is None:
        model_bundle = load_audio_model()
        model = model_bundle["model"]
        checkpoint = model_bundle["checkpoint"]
    prediction = predict_audio_array(
        model=model,
        checkpoint=checkpoint,
        audio=vad_result["audio"],
        input_sr=vad_result["sample_rate"],
    )
    normal_voice_activity = is_normal_voice_activity(prediction)
    return {
        "ok": True,
        "vad": vad_result,
        "prediction": prediction,
        "normal_voice_activity": normal_voice_activity,
        "debug": {
            "vad_state": vad_result["vad_state"],
            "noise_floor": vad_result["noise_floor"],
            "start_threshold": vad_result["start_threshold"],
            "end_threshold": vad_result["end_threshold"],
            "segment_duration": vad_result["segment_duration"],
            "pre_roll_seconds": PRE_ROLL_SECONDS,
            "normal_voice_activity": normal_voice_activity,
            "top3": prediction.get("top3", []),
            "model_path": str(MODEL_PATH),
            "confidence_threshold": CONFIDENCE_THRESHOLD,
            "aggregation": prediction.get("aggregation"),
            "segments_used": prediction.get("segments_used"),
            "model_sample_rate": prediction.get("model_sample_rate"),
            "n_mels": prediction.get("n_mels"),
            "segment_seconds": prediction.get("segment_seconds"),
            "target_frames": prediction.get("target_frames"),
        },
    }


def is_normal_voice_activity(prediction: dict[str, Any]) -> bool:
    category = str(
        prediction.get("neutral_category")
        or prediction.get("vocal_response_category")
        or prediction.get("display_label")
        or ""
    ).strip().lower().replace(" ", "_")
    label = str(prediction.get("display_label") or "").strip().lower()
    return category in {
        "neutral_vocal_pattern",
        "neutral_vocal_response_pattern",
        "normal_voice_activity",
        "vocal_response_detected",
    } or label == "normal voice activity"


def _vad_skip(
    reason: str,
    vad_state: str,
    noise_floor: float,
    start_threshold: float,
    end_threshold: float,
    segment_duration: float = 0.0,
) -> dict[str, Any]:
    return {
        "ok": False,
        "reason": reason,
        "vad_state": vad_state,
        "noise_floor": round(float(noise_floor), 5),
        "start_threshold": round(float(start_threshold), 5),
        "end_threshold": round(float(end_threshold), 5),
        "segment_duration": round(float(segment_duration), 3),
    }
