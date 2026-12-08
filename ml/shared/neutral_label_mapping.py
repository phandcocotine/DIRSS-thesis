"""Neutral multi-class label mapping for ML outputs.

The trained facial and audio models may internally classify labels from
emotion-based datasets. Those internal labels are useful for learning
structured facial and vocal patterns, but they must not be shown as conclusions
about a person.

This module is an output-safety layer. It maps internal model classes into
neutral behavioral pattern categories before events are used by fusion,
backend, frontend, reports, or summaries.
"""

from __future__ import annotations

import re
from typing import Any

from ml.shared.label_mapping import BANNED_UI_LABELS


DEFAULT_FACIAL_LABEL = "facial response pattern detected"
DEFAULT_AUDIO_LABEL = "vocal response pattern detected"
DEFAULT_FUSED_LABEL = "cross-modal response pattern observed"

FACIAL_NEUTRAL_LABEL_MAP = {
    "happiness": "brief facial movement pattern",
    "surprise": "brief facial movement pattern",
    "repression": "sustained facial tension pattern",
    "others": DEFAULT_FACIAL_LABEL,
    "anger": "high-intensity facial response pattern",
    "angry": "high-intensity facial response pattern",
    "disgust": "localized facial response pattern",
    "fear": "high-intensity facial response pattern",
    "sadness": "low-intensity facial response pattern",
    "sad": "low-intensity facial response pattern",
    # CASME II objective categories are Action Unit/movement groups, not
    # person-level emotion labels. These deliberately neutral names replace
    # opaque class numbers at the application boundary.
    "objective_1": "lip-corner movement pattern",
    "objective_2": "brow and eyelid movement pattern",
    "objective_3": "brow-lowering movement pattern",
    "objective_4": "lower-face movement pattern",
    "objective_5": "mixed brow and lower-face movement pattern",
    "objective_6": "lip-tightening movement pattern",
    "objective_7": "mixed facial movement pattern",
    "objective_7_mixed_or_rare": "mixed facial movement pattern",
    "facial_movement_signal": "brief facial movement pattern",
    "brief_facial_response_pattern": "brief facial response pattern",
    "localized_facial_response_pattern": "localized facial response pattern",
    "sustained_facial_movement_pattern": "sustained facial movement pattern",
    "potential_behavioral_response_event": DEFAULT_FACIAL_LABEL,
    "behavioral_signal_detected": DEFAULT_FACIAL_LABEL,
}

AUDIO_NEUTRAL_LABEL_MAP = {
    "ang": "elevated vocal intensity pattern",
    "anger": "elevated vocal intensity pattern",
    "dis": "vocal tension indicator",
    "disgust": "vocal tension indicator",
    "fea": "irregular vocal response pattern",
    "fear": "irregular vocal response pattern",
    "hap": "elevated vocal intensity pattern",
    "happy": "elevated vocal intensity pattern",
    "neu": "neutral vocal response pattern",
    "neutral": "neutral vocal response pattern",
    "sad": "reduced vocal energy pattern",
    "sadness": "reduced vocal energy pattern",
    "calm": "neutral vocal response pattern",
    "normal_voice_activity": "normal voice activity",
    "long_pause": "speech hesitation pattern",
    "speech_pause_pattern": "speech pause pattern",
    "silence": "speech hesitation pattern",
    "vocal_response_detected": DEFAULT_AUDIO_LABEL,
    "elevated_vocal_response": "elevated vocal intensity pattern",
    "low-energy_vocal_response": "reduced vocal energy pattern",
    "voice_activity_change": "irregular vocal response pattern",
    "neutral_vocal_pattern": "neutral vocal response pattern",
    "long_pause_observed": "speech hesitation pattern",
    "silence_pattern_observed": "speech hesitation pattern",
}

FUSED_NEUTRAL_LABEL_MAP = {
    "cross_modal": DEFAULT_FUSED_LABEL,
    "synchronized": "synchronized facial-vocal response pattern",
    "high_priority": "high-priority review segment",
    "correlated": "correlated response observed",
}

NEUTRAL_OUTPUT_LABELS = {
    *FACIAL_NEUTRAL_LABEL_MAP.values(),
    *AUDIO_NEUTRAL_LABEL_MAP.values(),
    *FUSED_NEUTRAL_LABEL_MAP.values(),
}


def normalize_internal_label(internal_label: str | None) -> str:
    """Normalize internal labels before dictionary lookup."""

    if internal_label is None:
        return ""

    return str(internal_label).strip().lower().replace(" ", "_")


def contains_banned_wording(text: str) -> bool:
    """Return True if text contains a banned user-facing word or phrase."""

    normalized_text = str(text).strip().lower()

    for banned_label in BANNED_UI_LABELS:
        pattern = r"\b" + re.escape(banned_label.lower()) + r"\b"
        if re.search(pattern, normalized_text):
            return True

    return False


def validate_neutral_text(text: str) -> None:
    """Raise an error if generated output text contains banned wording."""

    if contains_banned_wording(text):
        raise ValueError(f"Generated text contains banned wording: {text}")


def validate_neutral_label(label: str) -> str:
    """Validate and return a generated neutral label."""

    validate_neutral_text(label)
    return label


def map_facial_label(internal_label: str | None) -> str:
    """Map an internal facial model label to a neutral behavioral pattern.

    Internal labels may come from emotion-style datasets. The returned label is
    the only wording that should be exposed outside the ML/debugging layer.
    """

    label_key = normalize_internal_label(internal_label)
    mapped_label = FACIAL_NEUTRAL_LABEL_MAP.get(label_key, DEFAULT_FACIAL_LABEL)
    return validate_neutral_label(mapped_label)


def map_audio_label(internal_label: str | None) -> str:
    """Map an internal audio model label to a neutral vocal pattern."""

    label_key = normalize_internal_label(internal_label)
    mapped_label = AUDIO_NEUTRAL_LABEL_MAP.get(label_key, DEFAULT_AUDIO_LABEL)
    return validate_neutral_label(mapped_label)


def get_group_average_confidence(event_group: list[dict[str, Any]]) -> float:
    """Calculate average confidence for a fused event group."""

    if not event_group:
        return 0.0

    total_confidence = sum(float(event.get("confidence", 0.0)) for event in event_group)
    return total_confidence / len(event_group)


def get_cross_modal_timestamp_gap(event_group: list[dict[str, Any]]) -> float | None:
    """Return the smallest timestamp gap between facial and audio child events."""

    facial_times = [
        float(event.get("timestamp", 0.0))
        for event in event_group
        if event.get("type") == "facial"
    ]
    audio_times = [
        float(event.get("timestamp", 0.0))
        for event in event_group
        if event.get("type") == "audio"
    ]

    if not facial_times or not audio_times:
        return None

    return min(abs(facial_time - audio_time) for facial_time in facial_times for audio_time in audio_times)


def map_fused_label(event_group: list[dict[str, Any]]) -> str:
    """Map an aligned facial/audio group to a neutral fused label.

    This uses simple, transparent rules. It is not neural fusion and it does not
    claim a psychological state. It only describes the relationship between
    already-detected neutral signals.
    """

    average_confidence = get_group_average_confidence(event_group)
    timestamp_gap = get_cross_modal_timestamp_gap(event_group)

    if average_confidence >= 0.85:
        mapped_label = FUSED_NEUTRAL_LABEL_MAP["high_priority"]
    elif timestamp_gap is not None and timestamp_gap <= 1.5 and average_confidence >= 0.70:
        mapped_label = FUSED_NEUTRAL_LABEL_MAP["synchronized"]
    elif timestamp_gap is not None:
        mapped_label = FUSED_NEUTRAL_LABEL_MAP["cross_modal"]
    else:
        mapped_label = FUSED_NEUTRAL_LABEL_MAP["correlated"]

    return validate_neutral_label(mapped_label)
