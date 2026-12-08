"""Shared label mapping notes for future ML modules.

Phase 0 defines these mappings before real ML begins. Training scripts in later
phases should map internal model outputs to neutral labels before sending events
to the backend or frontend.
"""

ALLOWED_NEUTRAL_DISPLAY_LABELS = {
    "behavioral signal detected",
    "facial movement signal",
    "vocal response detected",
    "elevated vocal response",
    "low-energy vocal response",
    "vocal tension indicator",
    "voice activity change",
    "neutral vocal pattern",
    "long pause observed",
    "silence pattern observed",
    "correlated response observed",
    "potential behavioral response event",
    "segment recommended for review",
    "question marker",
}

BANNED_UI_LABELS = {
    "lie detected",
    "lying",
    "guilty",
    "dishonest",
    "deceptive",
    "truthful",
    "truthfulness",
    "anger",
    "angry",
    "fear",
    "sadness",
    "sad",
    "disgust",
    "happy",
    "emotion detected",
    "criminal",
}

FACIAL_INTERNAL_LABEL_TO_DISPLAY_LABEL = {
    "internal_facial_class_a": "facial movement signal",
    "internal_facial_class_b": "behavioral signal detected",
    "internal_facial_movement_peak": "facial movement signal",
    "internal_facial_low_movement": "behavioral signal detected",
}

AUDIO_INTERNAL_LABEL_TO_DISPLAY_LABEL = {
    "internal_audio_class_a": "voice activity change",
    "internal_audio_class_b": "vocal tension indicator",
    "internal_audio_elevated": "elevated vocal response",
    "internal_audio_low_energy": "low-energy vocal response",
    "internal_audio_neutral": "neutral vocal pattern",
    "internal_audio_long_pause": "long pause observed",
    "internal_audio_silence_pattern": "silence pattern observed",
}

FUSED_EVENT_INTERNAL_LABEL = "internal_correlated_behavioral_response"
FUSED_EVENT_TYPE = "correlated_behavioral_response"
FUSED_EVENT_DISPLAY_LABEL = "correlated response observed"


def map_internal_label_to_display_label(source: str, internal_label: str | None) -> str:
    if source == "facial":
        return FACIAL_INTERNAL_LABEL_TO_DISPLAY_LABEL.get(
            internal_label,
            "behavioral signal detected",
        )
    if source == "audio":
        return AUDIO_INTERNAL_LABEL_TO_DISPLAY_LABEL.get(
            internal_label,
            "vocal response detected",
        )
    if source == "fusion":
        return FUSED_EVENT_DISPLAY_LABEL
    if source == "question_marker":
        return "question marker"
    raise ValueError(f"Unknown event source: {source}")

