from typing import Any, Literal

from pydantic import BaseModel, Field
from app.schemas.event_schema import ClassScore


class LiveAnalyzeWindowRequest(BaseModel):
    timestamp: float = Field(ge=0)
    duration: float = Field(default=1.5, ge=0)
    frame_image_base64: str | None = None
    frame_sequence_base64: list[str] | None = None
    audio_blob_base64: str | None = None
    frame_metadata: dict[str, Any] | None = None
    audio_metadata: dict[str, Any] | None = None


class LiveMarker(BaseModel):
    class_scores: list[ClassScore] = Field(default_factory=list, max_length=32)
    type: Literal["facial", "audio", "fused"]
    label: str
    confidence: float = Field(ge=0, le=1)
    source: str = "live_window_analysis"
    inference_mode: str = "unknown"
    raw_confidence: float | None = Field(default=None, ge=0, le=1)
    confidence_source: str = "model_raw"
    feature_type: str | None = None
    buffer_size: int | None = Field(default=None, ge=0)
    predicted_class_index: int | None = Field(default=None, ge=0)
    mapped_pattern_category: str | None = None
    lighting_score: float | None = Field(default=None, ge=0, le=1)
    upper_motion: float | None = Field(default=None, ge=0)
    lower_motion: float | None = Field(default=None, ge=0)
    global_motion: float | None = Field(default=None, ge=0)
    mouth_motion: float | None = Field(default=None, ge=0)
    eyebrow_eye_motion: float | None = Field(default=None, ge=0)
    dominant_region: Literal["upper", "lower", "mixed", "none"] | None = None
    facial_response_score: float | None = Field(default=None, ge=0, le=1)
    audio_response_score: float | None = Field(default=None, ge=0, le=1)
    model_confidence: float | None = Field(default=None, ge=0, le=1)
    local_motion_score: float | None = Field(default=None, ge=0, le=1)
    temporal_spike_score: float | None = Field(default=None, ge=0, le=1)
    region_specificity_score: float | None = Field(default=None, ge=0, le=1)
    energy_change_score: float | None = Field(default=None, ge=0, le=1)
    pitch_or_spectral_change_score: float | None = Field(default=None, ge=0, le=1)
    pause_or_silence_score: float | None = Field(default=None, ge=0, le=1)
    speech_related_mouth_motion: bool | None = None
    normal_voice_activity: bool | None = None
    fusion_candidate: bool | None = None
    fusion_skipped_reason: str | None = None
    final_live_label: str | None = None
    debug_warning: str | None = None
    facial_trigger_reason: str | None = None
    facial_apex_index: int | None = Field(default=None, ge=0)
    facial_top3: list[dict[str, Any]] | None = None
    audio_vad_state: str | None = None
    audio_noise_floor: float | None = Field(default=None, ge=0)
    audio_segment_duration: float | None = Field(default=None, ge=0)
    speaker_label: str | None = None
    matched_speaker: str | None = None
    speaker_match_confidence: float | None = Field(default=None, ge=0, le=1)
    investigator_similarity: float | None = Field(default=None, ge=-1, le=1)
    interviewee_similarity: float | None = Field(default=None, ge=-1, le=1)
    investigator_score: float | None = Field(default=None, ge=-1, le=1)
    interviewee_score: float | None = Field(default=None, ge=-1, le=1)
    score_gap: float | None = Field(default=None, ge=0)
    speaker_match_status: str | None = None
    exclusion_reason: str | None = None
    raw_model_output: dict[str, Any] | None = None


class LiveDebugMetadata(BaseModel):
    marker_type: Literal["facial", "audio", "fused", "none"]
    inference_mode: str
    skipped_reason: str | None = None
    raw_confidence: float | None = Field(default=None, ge=0, le=1)
    confidence_source: str = "model_raw"
    feature_type: str | None = None
    buffer_size: int | None = Field(default=None, ge=0)
    predicted_class_index: int | None = Field(default=None, ge=0)
    mapped_pattern_category: str | None = None
    lighting_score: float | None = Field(default=None, ge=0, le=1)
    upper_motion: float | None = Field(default=None, ge=0)
    lower_motion: float | None = Field(default=None, ge=0)
    global_motion: float | None = Field(default=None, ge=0)
    mouth_motion: float | None = Field(default=None, ge=0)
    eyebrow_eye_motion: float | None = Field(default=None, ge=0)
    dominant_region: Literal["upper", "lower", "mixed", "none"] | None = None
    facial_response_score: float | None = Field(default=None, ge=0, le=1)
    audio_response_score: float | None = Field(default=None, ge=0, le=1)
    model_confidence: float | None = Field(default=None, ge=0, le=1)
    local_motion_score: float | None = Field(default=None, ge=0, le=1)
    temporal_spike_score: float | None = Field(default=None, ge=0, le=1)
    region_specificity_score: float | None = Field(default=None, ge=0, le=1)
    energy_change_score: float | None = Field(default=None, ge=0, le=1)
    pitch_or_spectral_change_score: float | None = Field(default=None, ge=0, le=1)
    pause_or_silence_score: float | None = Field(default=None, ge=0, le=1)
    speech_related_mouth_motion: bool | None = None
    normal_voice_activity: bool | None = None
    fusion_candidate: bool | None = None
    fusion_skipped_reason: str | None = None
    final_live_label: str | None = None
    debug_warning: str | None = None
    facial_trigger_reason: str | None = None
    facial_apex_index: int | None = Field(default=None, ge=0)
    facial_top3: list[dict[str, Any]] | None = None
    audio_vad_state: str | None = None
    audio_noise_floor: float | None = Field(default=None, ge=0)
    audio_segment_duration: float | None = Field(default=None, ge=0)
    speaker_label: str | None = None
    matched_speaker: str | None = None
    speaker_match_confidence: float | None = Field(default=None, ge=0, le=1)
    investigator_similarity: float | None = Field(default=None, ge=-1, le=1)
    interviewee_similarity: float | None = Field(default=None, ge=-1, le=1)
    investigator_score: float | None = Field(default=None, ge=-1, le=1)
    interviewee_score: float | None = Field(default=None, ge=-1, le=1)
    score_gap: float | None = Field(default=None, ge=0)
    speaker_match_status: str | None = None
    exclusion_reason: str | None = None
    raw_model_output: dict[str, Any] | None = None


class LiveAnalyzeWindowResponse(BaseModel):
    timestamp: float
    markers: list[LiveMarker] = Field(default_factory=list)
    debug_metadata: list[LiveDebugMetadata] = Field(default_factory=list)
