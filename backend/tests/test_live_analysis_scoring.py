from app.schemas.live_schema import LiveMarker
from app.services.live_analysis_service import (
    LIVE_FACIAL_CONFIDENCE_THRESHOLD,
    build_facial_signal_debug,
    get_fusion_skipped_reason,
    map_live_facial_internal_label_to_neutral,
    map_live_facial_pattern_category,
    should_trigger_live_candidate,
)
from collections import deque


def test_facial_threshold_matches_phase_7d_integration() -> None:
    assert LIVE_FACIAL_CONFIDENCE_THRESHOLD == 0.36


def test_objective_label_maps_to_neutral_live_label() -> None:
    assert (
        map_live_facial_internal_label_to_neutral("objective_2")
        == "brow and eyelid movement pattern"
    )


def test_motion_trigger_uses_adaptive_baseline() -> None:
    trigger, reason, current_motion, adaptive_threshold = should_trigger_live_candidate(
        upper_motion=0.03,
        lower_motion=0.01,
        global_motion=0.02,
        motion_history=deque([0.005] * 10, maxlen=40),
    )

    assert trigger is True
    assert reason == "motion_trigger_passed"
    assert current_motion == 0.03
    assert adaptive_threshold == 0.018


def test_low_lighting_adds_warning_without_response_score_gate() -> None:
    debug = {
        "upper_motion": 0.001,
        "lower_motion": 0.001,
        "global_motion": 0.001,
        "lighting_score": 0.22,
        "mean_motion_intensity": 0.001,
        "max_motion_intensity": 0.01,
        "std_motion_intensity": 0.0,
    }

    signal_debug = build_facial_signal_debug(
        model_confidence=0.34,
        feature_debug=debug,
    )

    assert signal_debug["debug_warning"] == "low_lighting_quality"
    assert "local_motion_score" not in signal_debug


def test_upper_face_pattern_from_localized_upper_motion() -> None:
    prediction = {"facial_response_category": "facial_movement_signal"}
    features = {}
    debug = {
        "upper_motion": 0.026,
        "lower_motion": 0.008,
        "lower_motion_normalized": 0.235,
        "global_motion": 0.012,
        "mean_motion_intensity": 0.006,
        "max_motion_intensity": 0.09,
        "std_motion_intensity": 0.002,
        "lighting_score": 0.6,
    }

    label = map_live_facial_pattern_category(
        prediction=prediction,
        feature_values=features,
        feature_debug=debug,
        raw_confidence=0.34,
    )

    assert label == "upper-face movement pattern"


def test_lower_face_pattern_from_localized_lower_motion() -> None:
    prediction = {"facial_response_category": "facial_movement_signal"}
    features = {}
    debug = {
        "upper_motion": 0.008,
        "lower_motion": 0.026,
        "lower_motion_normalized": 0.765,
        "global_motion": 0.012,
        "mean_motion_intensity": 0.006,
        "max_motion_intensity": 0.09,
        "std_motion_intensity": 0.002,
        "lighting_score": 0.6,
    }

    label = map_live_facial_pattern_category(
        prediction=prediction,
        feature_values=features,
        feature_debug=debug,
        raw_confidence=0.34,
    )

    assert label == "lower-face movement pattern"


def test_high_intensity_requires_stronger_raw_confidence() -> None:
    prediction = {"facial_response_category": "facial_movement_signal"}
    features = {}
    debug = {
        "upper_motion": 0.019,
        "lower_motion": 0.018,
        "lower_motion_normalized": 0.486,
        "global_motion": 0.014,
        "mean_motion_intensity": 0.009,
        "max_motion_intensity": 0.11,
        "std_motion_intensity": 0.002,
        "lighting_score": 0.6,
    }

    label = map_live_facial_pattern_category(
        prediction=prediction,
        feature_values=features,
        feature_debug=debug,
        raw_confidence=0.31,
    )

    assert label != "high-intensity facial response pattern"


def test_high_intensity_requires_clean_lighting() -> None:
    prediction = {"facial_response_category": "facial_movement_signal"}
    features = {}
    debug = {
        "upper_motion": 0.019,
        "lower_motion": 0.018,
        "lower_motion_normalized": 0.486,
        "global_motion": 0.014,
        "mean_motion_intensity": 0.009,
        "max_motion_intensity": 0.11,
        "std_motion_intensity": 0.002,
        "lighting_score": 0.22,
    }

    label = map_live_facial_pattern_category(
        prediction=prediction,
        feature_values=features,
        feature_debug=debug,
        raw_confidence=0.55,
    )

    assert label != "high-intensity facial response pattern"


def test_high_intensity_allowed_with_confident_clean_mixed_motion() -> None:
    prediction = {"facial_response_category": "facial_movement_signal"}
    features = {}
    debug = {
        "upper_motion": 0.019,
        "lower_motion": 0.018,
        "lower_motion_normalized": 0.486,
        "global_motion": 0.014,
        "mean_motion_intensity": 0.009,
        "max_motion_intensity": 0.11,
        "std_motion_intensity": 0.002,
        "lighting_score": 0.6,
    }

    label = map_live_facial_pattern_category(
        prediction=prediction,
        feature_values=features,
        feature_debug=debug,
        raw_confidence=0.55,
    )

    assert label == "high-intensity facial response pattern"


def test_fusion_blocks_speech_related_mouth_motion() -> None:
    facial_marker = LiveMarker(
        type="facial",
        label="lower-face movement pattern",
        confidence=0.34,
        speech_related_mouth_motion=True,
    )
    audio_marker = LiveMarker(
        type="audio",
        label="elevated vocal response pattern",
        confidence=0.62,
        audio_response_score=0.7,
        normal_voice_activity=False,
    )

    assert (
        get_fusion_skipped_reason(
            facial_marker=facial_marker,
            audio_marker=audio_marker,
        )
        == "speech_related_mouth_motion"
    )
