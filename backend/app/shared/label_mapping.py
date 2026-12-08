"""Shared label rules for model outputs and user-facing text.

Future ML models may predict dataset labels such as anger, fear, or happiness.
Those labels are allowed as internal research values only. Anything shown in the
UI, reports, exports, or summaries must use the neutral labels below.
"""

# Safe phrases that can be displayed to investigators.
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

# Words that must not be used as conclusions in the product.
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

# Facial model internal labels can be replaced later with CASME2/model classes.
# The values are neutral display labels that are safe for the interface.
FACIAL_INTERNAL_LABEL_TO_DISPLAY_LABEL = {
    "internal_facial_class_a": "facial movement signal",
    "internal_facial_class_b": "behavioral signal detected",
    "internal_facial_movement_peak": "facial movement signal",
    "internal_facial_low_movement": "behavioral signal detected",
}

# Audio model internal labels can include dataset-style groups later, but every
# value here is mapped to a neutral phrase before reaching users.
AUDIO_INTERNAL_LABEL_TO_DISPLAY_LABEL = {
    "internal_audio_class_a": "voice activity change",
    "internal_audio_class_b": "vocal tension indicator",
    "internal_audio_elevated": "elevated vocal response",
    "internal_audio_low_energy": "low-energy vocal response",
    "internal_audio_neutral": "neutral vocal pattern",
    "internal_audio_long_pause": "long pause observed",
    "internal_audio_silence_pattern": "silence pattern observed",
}

# Fused events are created when facial and audio events appear close together in
# time. They must stay neutral because fusion is only a review recommendation.
FUSED_EVENT_INTERNAL_LABEL = "internal_correlated_behavioral_response"
FUSED_EVENT_TYPE = "correlated_behavioral_response"
FUSED_EVENT_DISPLAY_LABEL = "correlated response observed"


def normalize_label(label: str) -> str:
    """Return a consistent lower-case label for validation and storage."""
    return label.strip().lower()


def ensure_safe_display_label(label: str) -> str:
    """Validate that a display label is neutral and not a banned conclusion."""
    normalized = normalize_label(label)
    if normalized not in ALLOWED_NEUTRAL_DISPLAY_LABELS:
        raise ValueError(f"Display label is not allowed: {label}")

    for banned_label in BANNED_UI_LABELS:
        if banned_label in normalized:
            raise ValueError(f"Display label contains banned wording: {banned_label}")

    return normalized


def map_internal_label_to_display_label(source: str, internal_label: str | None) -> str:
    """Convert an internal model/debug label into safe user-facing text."""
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

