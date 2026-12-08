from ml.shared.label_mapping import ALLOWED_NEUTRAL_DISPLAY_LABELS, BANNED_UI_LABELS


def is_allowed_display_label(label: str) -> bool:
    normalized = label.strip().lower()
    return normalized in ALLOWED_NEUTRAL_DISPLAY_LABELS
