import { useEffect, useRef, useState } from "react";
import { FaceMesh } from "@mediapipe/face_mesh";
import { useNavigate, useParams } from "react-router-dom";

import {
  analyzeLiveWindow,
  createNote,
  createQuestionMarker,
  getSessionDetail,
  getSessionEvents,
  updateSessionStatus,
  uploadSessionRecording,
} from "../api/client.js";
import { isSuperAdmin } from "../auth/currentUser.js";
import AppShell from "../components/layout/AppShell.jsx";
import ModelScoreMarker from "../components/ModelScoreMarker.jsx";
import { getNeutralFacialMovementLabel } from "../utils/facialMovementLabels.js";
import { getContainedVideoRect } from "../utils/landmarkPreview.js";

const LIVE_FRAME_BUFFER_LIMIT = 140;
const LIVE_FRAME_CAPTURE_MS = 1000 / 30;
const LIVE_ANALYSIS_INTERVAL_MS = 1000;
const LIVE_ANALYSIS_TIMEOUT_MS = 90000;
const LIVE_CAPTURE_FRAME_WIDTH = 640;
const LANDMARK_OVERLAY_MODE = "casme2_roi_dots";
const LANDMARK_OVERLAY_AFFECTS_INFERENCE = false;
const VIDEO_MIRRORED = true;
const AUDIO_PROCESSOR_BUFFER_SIZE = 4096;
const AUDIO_PRE_ROLL_SECONDS = 1.0;
const AUDIO_START_MULTIPLIER = 3.0;
const AUDIO_END_MULTIPLIER = 1.6;
const AUDIO_MIN_ABS_START_RMS = 0.012;
const AUDIO_MIN_SPEECH_SECONDS = 0.45;
const AUDIO_END_SILENCE_SECONDS = 0.7;
const AUDIO_MAX_SEGMENT_SECONDS = 7.0;
const AUDIO_QUEUE_DRAIN_TIMEOUT_MS = 120000;
const CALIBRATION_SECONDS = 2.0;
const AUDIO_INITIAL_CALIBRATION_SECONDS = 0.8;
const AUDIO_NOISE_HISTORY_LIMIT = 80;
const SELECTED_CAMERA_STORAGE_KEY = "live_interview_camera_id";
const AUDIO_MODE_STORAGE_KEY = "live_interview_audio_mode";
const SELECTED_INVESTIGATOR_MICROPHONE_STORAGE_KEY =
  "live_interview_investigator_microphone_id";
const SELECTED_INTERVIEWEE_MICROPHONE_STORAGE_KEY =
  "live_interview_interviewee_microphone_id";
const LEGACY_SELECTED_MICROPHONE_STORAGE_KEY = "live_interview_microphone_id";
const SPEAKER_ENROLLMENT_STORAGE_PREFIX = "live_interview_speaker_profiles";
const EYEBROW_LANDMARKS = new Set([
  46, 52, 53, 55, 65, 66, 70, 105, 107, 276, 282, 283, 285, 295, 296, 300,
  334, 336,
]);
const EYE_LANDMARKS = new Set([
  33, 133, 159, 145, 153, 154, 155, 157, 158, 160, 161, 163, 263, 362, 386,
  374, 380, 381, 382, 384, 385, 387, 388, 390,
]);
const MOUTH_LANDMARKS = new Set([
  0, 13, 14, 17, 37, 39, 40, 61, 78, 80, 81, 82, 84, 87, 88, 91, 95, 146,
  178, 181, 185, 191, 267, 269, 270, 291, 308, 310, 311, 312, 314, 317, 318,
  321, 324, 375, 402, 405, 409, 415,
]);

export default function LiveInterviewPage() {
  const { sessionId } = useParams();
  const navigate = useNavigate();
  const [session, setSession] = useState(null);
  const [events, setEvents] = useState([]);
  const [elapsedSeconds, setElapsedSeconds] = useState(0);
  const [isTimerRunning, setIsTimerRunning] = useState(false);
  const [mediaStream, setMediaStream] = useState(null);
  const [permissionStatus, setPermissionStatus] = useState("not requested");
  const [permissionError, setPermissionError] = useState("");
  const [audioCaptureStatus, setAudioCaptureStatus] = useState({
    investigator: "not started",
    interviewee: "not started",
  });
  const [landmarkStatus, setLandmarkStatus] = useState("not started");
  const [liveMarkers, setLiveMarkers] = useState([]);
  const [liveDebugMetadata, setLiveDebugMetadata] = useState([]);
  const [frameBufferCount, setFrameBufferCount] = useState(0);
  const [audioVadDebug, setAudioVadDebug] = useState({
    investigator: {
      audio_vad_state: "not_started",
      noise_floor: null,
      start_threshold: null,
      current_rms: null,
      audio_segment_duration: null,
      last_audio_backend_reason: null,
    },
    interviewee: {
      audio_vad_state: "not_started",
      noise_floor: null,
      start_threshold: null,
      current_rms: null,
      audio_segment_duration: null,
      last_audio_backend_reason: null,
    },
  });
  const [isLoading, setIsLoading] = useState(true);
  const [errorMessage, setErrorMessage] = useState("");
  const [actionMessage, setActionMessage] = useState("");
  const [actionError, setActionError] = useState("");
  const [markerText, setMarkerText] = useState("");
  const [markerTag, setMarkerTag] = useState("");
  const [noteText, setNoteText] = useState("");
  const [isSubmittingMarker, setIsSubmittingMarker] = useState(false);
  const [isSubmittingNote, setIsSubmittingNote] = useState(false);
  const [isUpdatingStatus, setIsUpdatingStatus] = useState(false);
  const isSessionCompleted = session?.status === "completed";
  const videoRef = useRef(null);
  const landmarkCanvasRef = useRef(null);
  const audioRecorderRef = useRef({});
  const audioVadRef = useRef({});
  const audioDetectionArmedRef = useRef(false);
  const sessionRecordingRef = useRef(null);
  const sessionRecordingChunksRef = useRef([]);
  const recordingMixContextRef = useRef(null);
  const elapsedSecondsRef = useRef(0);
  const isTimerRunningRef = useRef(false);
  const mediaStreamRef = useRef(null);
  const intervieweeAudioStreamRef = useRef(null);
  const mediaInitPromiseRef = useRef(null);
  const overlayDebugRef = useRef(null);
  const audioVadDebugRef = useRef(null);
  const pendingAudioSegmentsRef = useRef({ investigator: [], interviewee: [] });
  const nextAudioSegmentIdRef = useRef(1);
  const frameBufferRef = useRef([]);
  const frameCaptureStatsRef = useRef({
    firstCaptureAt: null,
    lastCaptureAt: null,
    lastSourceTime: null,
    capturedFrames: 0,
    duplicateFrames: 0,
    estimatedDroppedFrames: 0,
  });
  const frameTimestampBufferRef = useRef([]);
  const visualRequestStatsRef = useRef({ lastRoundTripMs: null });
  const isVisualAnalysisPendingRef = useRef(false);
  const isAudioAnalysisPendingRef = useRef(false);
  const faceMeshRef = useRef(null);
  const faceMeshAnimationRef = useRef(null);
  const faceMeshProcessingRef = useRef(false);
  const [overlayDebug, setOverlayDebug] = useState({
    videoWidth: 0,
    videoHeight: 0,
    canvasWidth: 0,
    canvasHeight: 0,
    clientWidth: 0,
    clientHeight: 0,
    mirrored: VIDEO_MIRRORED,
    overlay_affects_inference: LANDMARK_OVERLAY_AFFECTS_INFERENCE,
    face_detected: false,
    landmark_count: 0,
    last_detection_time: null,
  });

  function loadSessionData() {
    setIsLoading(true);
    return Promise.all([getSessionDetail(sessionId), getSessionEvents(sessionId)])
      .then(([sessionResponse, eventResponse]) => {
        setSession(sessionResponse);
        setEvents(eventResponse);
        setErrorMessage("");
      })
      .catch((error) => {
        setErrorMessage(error.message);
      })
      .finally(() => {
        setIsLoading(false);
      });
  }

  useEffect(() => {
    loadSessionData();
  }, [sessionId]);

  useEffect(() => {
    if (videoRef.current && mediaStream) {
      videoRef.current.srcObject = mediaStream;
    }
  }, [mediaStream]);

  useEffect(() => {
    mediaStreamRef.current = mediaStream;
  }, [mediaStream]);

  useEffect(() => {
    elapsedSecondsRef.current = elapsedSeconds;
  }, [elapsedSeconds]);

  useEffect(() => {
    isTimerRunningRef.current = isTimerRunning;
  }, [isTimerRunning]);

  useEffect(() => {
    overlayDebugRef.current = overlayDebug;
  }, [overlayDebug]);

  useEffect(() => {
    audioVadDebugRef.current = audioVadDebug;
  }, [audioVadDebug]);

  useEffect(() => {
    if (!isTimerRunning) {
      return undefined;
    }

    const intervalId = window.setInterval(() => {
      setElapsedSeconds((currentSeconds) => currentSeconds + 1);
    }, 1000);

    return () => {
      window.clearInterval(intervalId);
    };
  }, [isTimerRunning]);

  useEffect(() => {
    if (!isTimerRunning) {
      return undefined;
    }

    const intervalId = window.setInterval(() => {
      if (isVisualAnalysisPendingRef.current) {
        return;
      }
      submitLiveAnalysisWindow({
        timestamp: elapsedSecondsRef.current,
      });
    }, LIVE_ANALYSIS_INTERVAL_MS);

    return () => {
      window.clearInterval(intervalId);
    };
  }, [isTimerRunning, mediaStream, sessionId]);

  useEffect(() => {
    initializeMedia().catch(() => {
      // Permission status is already shown in the page.
    });

    return () => {
      stopMediaTracks();
    };
  }, []);

  useEffect(() => {
    if (!mediaStream) {
      return undefined;
    }

    startFaceLandmarkOverlay();

    return () => {
      stopFaceLandmarkOverlay();
    };
  }, [mediaStream]);

  useEffect(() => {
    const video = videoRef.current;
    if (!video || !mediaStream) {
      return undefined;
    }

    syncLandmarkCanvasSize();
    const resizeObserver = new ResizeObserver(() => {
      syncLandmarkCanvasSize();
    });
    resizeObserver.observe(video);
    window.addEventListener("resize", syncLandmarkCanvasSize);

    return () => {
      resizeObserver.disconnect();
      window.removeEventListener("resize", syncLandmarkCanvasSize);
    };
  }, [mediaStream]);

  useEffect(() => {
    if (!mediaStream || !isTimerRunning) {
      return undefined;
    }

    const intervalId = window.setInterval(() => {
      const frameImage = captureFrameImage(LIVE_CAPTURE_FRAME_WIDTH);
      if (!frameImage) {
        return;
      }
      if (videoRef.current?.currentTime === frameCaptureStatsRef.current.lastSourceTime) {
        frameCaptureStatsRef.current.duplicateFrames += 1;
        return;
      }
      const captureSample = recordFrameCaptureSample();
      frameBufferRef.current = [
        ...frameBufferRef.current,
        frameImage,
      ].slice(-LIVE_FRAME_BUFFER_LIMIT);
      frameTimestampBufferRef.current = [
        ...frameTimestampBufferRef.current,
        captureSample,
      ].slice(-LIVE_FRAME_BUFFER_LIMIT);
      setFrameBufferCount(frameBufferRef.current.length);
    }, LIVE_FRAME_CAPTURE_MS);

    return () => {
      window.clearInterval(intervalId);
    };
  }, [mediaStream, isTimerRunning]);

  function recordFrameCaptureSample() {
    const now = performance.now();
    const sourceTime = Number(videoRef.current?.currentTime);
    const stats = frameCaptureStatsRef.current;
    if (stats.firstCaptureAt === null) {
      stats.firstCaptureAt = now;
    }
    if (stats.lastCaptureAt !== null) {
      const elapsed = now - stats.lastCaptureAt;
      stats.estimatedDroppedFrames += Math.max(
        0,
        Math.round(elapsed / LIVE_FRAME_CAPTURE_MS) - 1,
      );
    }
    if (
      Number.isFinite(sourceTime) &&
      stats.lastSourceTime !== null &&
      sourceTime <= stats.lastSourceTime + 0.0001
    ) {
      stats.duplicateFrames += 1;
    }
    stats.lastCaptureAt = now;
    stats.lastSourceTime = Number.isFinite(sourceTime)
      ? sourceTime
      : stats.lastSourceTime;
    stats.capturedFrames += 1;
    return {
      capture_time_ms: Number(now.toFixed(2)),
      source_time_seconds: Number.isFinite(sourceTime)
        ? Number(sourceTime.toFixed(4))
        : null,
    };
  }

  function getFrameCaptureMetrics() {
    const stats = frameCaptureStatsRef.current;
    const elapsedMs =
      stats.firstCaptureAt !== null && stats.lastCaptureAt !== null
        ? stats.lastCaptureAt - stats.firstCaptureAt
        : 0;
    return {
      effective_capture_fps:
        elapsedMs > 0
          ? Number((((stats.capturedFrames - 1) * 1000) / elapsedMs).toFixed(2))
          : null,
      captured_frame_count: stats.capturedFrames,
      duplicate_frame_count: stats.duplicateFrames,
      estimated_dropped_frame_count: stats.estimatedDroppedFrames,
    };
  }

  function submitLiveAnalysisWindow({
    timestamp,
    audioBlobBase64 = null,
    audioRole = "single",
    audioStatusMessage = null,
    queuedAudioSegment = null,
  }) {
    const isAudioRequest = Boolean(audioBlobBase64);
    if (!isTimerRunningRef.current && !isAudioRequest) {
      return Promise.resolve(null);
    }
    const pendingRef = isAudioRequest
      ? isAudioAnalysisPendingRef
      : isVisualAnalysisPendingRef;
    if (pendingRef.current) {
      return Promise.resolve(null);
    }

    pendingRef.current = true;

    const configuredAudioMode =
      window.localStorage.getItem(AUDIO_MODE_STORAGE_KEY) ?? "single";
    const captureChannel =
      configuredAudioMode === "single" ? "single" : audioRole;
    const currentOverlayDebug = overlayDebugRef.current ?? overlayDebug;
    const currentAudioDebug =
      audioVadDebugRef.current?.[audioRole] ?? audioVadDebug[audioRole] ?? audioVadDebug.interviewee;

    if (audioBlobBase64) {
      setAudioCaptureStatus((currentStatus) => ({
        ...currentStatus,
        [audioRole]: "Checking captured speech",
      }));
    }
    let requestSucceeded = false;
    const requestStartedAt = performance.now();
    const videoTrackSettings = mediaStream?.getVideoTracks?.()[0]?.getSettings?.() ?? {};
    const captureMetrics = getFrameCaptureMetrics();

    return withTimeout(
      analyzeLiveWindow(sessionId, {
        timestamp,
        duration: LIVE_ANALYSIS_INTERVAL_MS / 1000,
        frame_image_base64: isAudioRequest
          ? null
          : captureFrameImage(LIVE_CAPTURE_FRAME_WIDTH),
        frame_sequence_base64: isAudioRequest ? [] : frameBufferRef.current,
        audio_blob_base64: audioBlobBase64,
        frame_metadata: {
          video_track_active: Boolean(mediaStream?.getVideoTracks().length),
          buffered_frame_count: frameBufferRef.current.length,
          capture_interval_ms: LIVE_FRAME_CAPTURE_MS,
          capture_frame_width: LIVE_CAPTURE_FRAME_WIDTH,
          actual_track_width: videoTrackSettings.width ?? null,
          actual_track_height: videoTrackSettings.height ?? null,
          actual_track_frame_rate: videoTrackSettings.frameRate ?? null,
          ...captureMetrics,
          previous_visual_round_trip_ms:
            visualRequestStatsRef.current.lastRoundTripMs,
          frame_timestamps: isAudioRequest
            ? []
            : frameTimestampBufferRef.current,
          overlay_mode: LANDMARK_OVERLAY_MODE,
          overlay_affects_inference: LANDMARK_OVERLAY_AFFECTS_INFERENCE,
          videoWidth: currentOverlayDebug.videoWidth,
          videoHeight: currentOverlayDebug.videoHeight,
          canvasWidth: currentOverlayDebug.canvasWidth,
          canvasHeight: currentOverlayDebug.canvasHeight,
          clientWidth: currentOverlayDebug.clientWidth,
          clientHeight: currentOverlayDebug.clientHeight,
          display_mirrored: VIDEO_MIRRORED,
          inference_mirrored: false,
          face_detected: currentOverlayDebug.face_detected,
          landmark_count: currentOverlayDebug.landmark_count,
          last_detection_time: currentOverlayDebug.last_detection_time,
        },
        audio_metadata: {
          audio_track_active: Boolean(
            (audioRole === "investigator" ? mediaStream : intervieweeAudioStreamRef.current ?? mediaStream)
              ?.getAudioTracks().length,
          ),
          recorder_state: audioRecorderRef.current[audioRole]?.state ?? "not available",
          frontend_vad_state: currentAudioDebug.audio_vad_state,
          noise_floor: currentAudioDebug.noise_floor,
          start_threshold: currentAudioDebug.start_threshold,
          current_rms: currentAudioDebug.current_rms,
          audio_segment_duration: currentAudioDebug.audio_segment_duration,
          speaker_profiles: audioBlobBase64 ? getSpeakerProfiles() : null,
          capture_channel: captureChannel,
        },
      }),
      LIVE_ANALYSIS_TIMEOUT_MS,
      "Live analysis request took too long. The backend may still be loading local models.",
    )
      .then((analysis) => {
        requestSucceeded = true;
        if (queuedAudioSegment) {
          removeQueuedAudioSegment(queuedAudioSegment);
        }
        const returnedMarkers = analysis.markers ?? [];
        const debugItems = analysis.debug_metadata ?? [];
        setLiveDebugMetadata(debugItems);
        const audioDebugItem = debugItems.find((item) => item.marker_type === "audio");
        if (audioDebugItem) {
          setAudioVadDebug((currentDebug) => ({
            ...currentDebug,
            [audioRole]: {
              ...currentDebug[audioRole],
              audio_vad_state:
                audioDebugItem.audio_vad_state ?? currentDebug[audioRole].audio_vad_state,
              noise_floor: audioDebugItem.audio_noise_floor ?? currentDebug[audioRole].noise_floor,
              audio_segment_duration:
                audioDebugItem.audio_segment_duration ??
                currentDebug[audioRole].audio_segment_duration,
              last_audio_backend_reason:
                audioDebugItem.skipped_reason ?? audioStatusMessage ?? "model_checked_segment",
            },
          }));
          if (audioDebugItem.skipped_reason) {
            setAudioCaptureStatus((currentStatus) => ({
              ...currentStatus,
              [audioRole]: `Checked: ${audioDebugItem.skipped_reason}`,
            }));
          } else if (audioBlobBase64) {
            setAudioCaptureStatus((currentStatus) => ({
              ...currentStatus,
              [audioRole]: "Speech checked",
            }));
          }
        }
        if (
          audioBlobBase64 &&
          returnedMarkers.some((marker) => marker.type === "audio")
        ) {
          setAudioCaptureStatus((currentStatus) => ({
            ...currentStatus,
            [audioRole]: "Speech checked",
          }));
          setAudioVadDebug((currentDebug) => ({
            ...currentDebug,
            [audioRole]: {
              ...currentDebug[audioRole],
              audio_vad_state: "model_checked_segment",
              last_audio_backend_reason: "stored_audio_marker",
            },
          }));
        }
        if (
          audioBlobBase64 &&
          !audioDebugItem &&
          !returnedMarkers.some((marker) => marker.type === "audio")
        ) {
          setAudioCaptureStatus((currentStatus) => ({
            ...currentStatus,
            [audioRole]: "Speech checked",
          }));
          setAudioVadDebug((currentDebug) => ({
            ...currentDebug,
            [audioRole]: {
              ...currentDebug[audioRole],
              audio_vad_state: "model_checked_segment",
              last_audio_backend_reason: "no_audio_marker_returned",
            },
          }));
        }
        if (returnedMarkers.length > 0) {
          setLiveMarkers((currentMarkers) => [
            ...returnedMarkers.map((marker) => ({
              ...marker,
              timestamp: analysis.timestamp,
            })),
            ...currentMarkers,
          ].slice(0, 20));
          loadSessionData();
        }
        return null;
      })
      .catch((error) => {
        setActionError(error.message);
        if (audioBlobBase64) {
          setAudioCaptureStatus((currentStatus) => ({
            ...currentStatus,
            [audioRole]: `Check delayed (${error.message})`,
          }));
        }
        setAudioVadDebug((currentDebug) => ({
          ...currentDebug,
          [audioRole]: {
            ...currentDebug[audioRole],
            last_audio_backend_reason: error.message,
          },
        }));
      })
      .finally(() => {
        if (!isAudioRequest) {
          visualRequestStatsRef.current.lastRoundTripMs = Number(
            (performance.now() - requestStartedAt).toFixed(1),
          );
        }
        pendingRef.current = false;
        if (isAudioRequest && getPendingAudioSegmentCount() > 0) {
          window.setTimeout(() => {
            flushQueuedAudioSegment();
          }, requestSucceeded ? 0 : 1500);
        }
      });
  }

  function withTimeout(promise, timeoutMs, message) {
    return new Promise((resolve, reject) => {
      const timeoutId = window.setTimeout(() => {
        reject(new Error(message));
      }, timeoutMs);
      promise
        .then(resolve)
        .catch(reject)
        .finally(() => {
          window.clearTimeout(timeoutId);
        });
    });
  }

  function getPendingAudioSegmentCount() {
    return (
      pendingAudioSegmentsRef.current.investigator.length +
      pendingAudioSegmentsRef.current.interviewee.length
    );
  }

  function peekNextAudioSegment() {
    const candidates = [
      pendingAudioSegmentsRef.current.investigator[0],
      pendingAudioSegmentsRef.current.interviewee[0],
    ].filter(Boolean);
    if (!candidates.length) {
      return null;
    }
    return candidates.sort((first, second) => first.timestamp - second.timestamp)[0];
  }

  function removeQueuedAudioSegment(segment) {
    pendingAudioSegmentsRef.current[segment.role] =
      pendingAudioSegmentsRef.current[segment.role].filter(
        (candidate) => candidate.id !== segment.id,
      );
  }

  function queueAudioSegment(role, audioBlobBase64, timestamp) {
    pendingAudioSegmentsRef.current[role] = [
      ...pendingAudioSegmentsRef.current[role],
      {
        id: nextAudioSegmentIdRef.current++,
        role,
        audioBlobBase64,
        timestamp,
      },
    ];

    const queuedCount = pendingAudioSegmentsRef.current[role].length;
    setAudioCaptureStatus((currentStatus) => ({
      ...currentStatus,
      [role]: `Speech captured (${queuedCount} waiting)` ,
    }));
    setAudioVadDebug((currentDebug) => ({
      ...currentDebug,
      [role]: {
        ...currentDebug[role],
        last_audio_backend_reason: `queued_${queuedCount}`,
      },
    }));
  }

  function flushQueuedAudioSegment() {
    if (
      isAudioAnalysisPendingRef.current ||
      getPendingAudioSegmentCount() === 0
    ) {
      return Promise.resolve(null);
    }

    const queuedAudioSegment = peekNextAudioSegment();
    return submitLiveAnalysisWindow({
      timestamp: queuedAudioSegment.timestamp,
      audioBlobBase64: queuedAudioSegment.audioBlobBase64,
      audioRole: queuedAudioSegment.role,
      audioStatusMessage: "queued_speech_segment_sent",
      queuedAudioSegment,
    });
  }

  function waitForAudioQueueToDrain(timeoutMs = AUDIO_QUEUE_DRAIN_TIMEOUT_MS) {
    const startedAt = Date.now();
    flushQueuedAudioSegment();
    return new Promise((resolve, reject) => {
      const checkQueue = () => {
        if (
          getPendingAudioSegmentCount() === 0 &&
          !isAudioAnalysisPendingRef.current
        ) {
          resolve();
          return;
        }
        if (Date.now() - startedAt >= timeoutMs) {
          reject(
            new Error(
              "Captured speech is still being saved. Keep this page open and try ending the session again.",
            ),
          );
          return;
        }
        window.setTimeout(checkQueue, 250);
      };
      checkQueue();
    });
  }

  function formatElapsedTime(totalSeconds) {
    const minutes = Math.floor(totalSeconds / 60);
    const seconds = totalSeconds % 60;
    return `${String(minutes).padStart(2, "0")}:${String(seconds).padStart(2, "0")}`;
  }

  function formatSignalTimestamp(timestamp) {
    const numericTimestamp = Number(timestamp);
    if (!Number.isFinite(numericTimestamp)) {
      return "0s";
    }
    return `${Math.round(numericTimestamp)}s`;
  }

  function formatSignalSource(source) {
    if (source === "fusion") {
      return "FUSED";
    }
    return String(source ?? "signal").toUpperCase();
  }

  function getStoredEventTime(event) {
    return Number(
      event.timestamp ??
        event.review_start_time ??
        event.timestamp_start ??
        event.timestampStart ??
        0,
    );
  }

  function getStoredEventSource(event) {
    const source = String(event.source ?? "").toLowerCase();
    const eventType = String(event.event_type ?? "").toLowerCase();
    if (
      source.includes("fusion") ||
      source.includes("fused") ||
      eventType.includes("fusion") ||
      eventType.includes("fused") ||
      eventType === "correlated_behavioral_response"
    ) {
      return "fusion";
    }
    if (
      source.includes("audio") ||
      source.includes("vocal") ||
      eventType.includes("audio") ||
      eventType.includes("vocal")
    ) {
      return "audio";
    }
    if (
      source.includes("facial") ||
      eventType.includes("facial") ||
      eventType.includes("behavioral_signal")
    ) {
      return "facial";
    }
    return "note";
  }

  function getReadableVadState(vadState) {
    const labels = {
      not_started: "Not ready yet",
      audio_initialized: "Ready to listen",
      calibrating_background_audio: "Checking background sound",
      waiting_for_voice: "Ready to listen",
      recording_speech_segment: "Speech being captured",
      skipped_silence_no_voice: "Ready to listen",
      model_checked_segment: "Latest speech checked",
    };
    return labels[vadState] ?? String(vadState ?? "Not available").replaceAll("_", " ");
  }

  function getAudioLevelPercent(level, maximum = 0.04) {
    const numericLevel = Number(level);
    if (!Number.isFinite(numericLevel) || numericLevel <= 0) {
      return 0;
    }
    return Math.round(Math.min(100, (numericLevel / maximum) * 100));
  }

  function getAudioLevelLabel(level, type) {
    const numericLevel = Number(level);
    if (!Number.isFinite(numericLevel)) return "Checking";
    if (type === "background") {
      if (numericLevel < 0.004) return "Quiet";
      if (numericLevel < 0.012) return "Low";
      return "Noticeable";
    }
    if (numericLevel < 0.004) return "Quiet";
    if (numericLevel < 0.012) return "Low";
    if (numericLevel < 0.03) return "Clear";
    return "High";
  }

  function renderAudioLevelBar(label, level, type) {
    const levelLabel = getAudioLevelLabel(level, type);
    return (
      <div className="audio-level-meter">
        <div>
          <span>{label}</span>
          <strong>{levelLabel}</strong>
        </div>
        <span
          aria-label={`${label}: ${levelLabel}`}
          aria-valuemax="100"
          aria-valuemin="0"
          aria-valuenow={getAudioLevelPercent(level)}
          className={`audio-level-bar ${type}`}
          role="progressbar"
        >
          <span style={{ width: `${getAudioLevelPercent(level)}%` }} />
        </span>
      </div>
    );
  }

  function assignTimelineLanes(items) {
    const buckets = items.reduce((groups, item) => {
      const bucket = Math.round(item.timestamp * 2) / 2;
      groups[bucket] = [...(groups[bucket] ?? []), item];
      return groups;
    }, {});

    return items.map((item) => {
      const bucket = Math.round(item.timestamp * 2) / 2;
      const nearbyItems = buckets[bucket] ?? [];
      const hasAudioAndFusion =
        nearbyItems.some((nearbyItem) => ["audio", "vocal"].includes(nearbyItem.type)) &&
        nearbyItems.some((nearbyItem) => ["fusion", "fused"].includes(nearbyItem.type));
      if (!hasAudioAndFusion) {
        return { ...item, lane: 0, compressed: false };
      }
      if (["audio", "vocal"].includes(item.type)) {
        return { ...item, lane: 1, compressed: true };
      }
      if (["fusion", "fused"].includes(item.type)) {
        return { ...item, lane: 0, compressed: true };
      }
      return { ...item, lane: 2, compressed: false };
    });
  }

  function formatSignalLabel(label) {
    const neutralLabel = getNeutralFacialMovementLabel(label);
    if (!neutralLabel) {
      return "Signal pattern";
    }
    return `${neutralLabel.charAt(0).toUpperCase()}${neutralLabel.slice(1)}`;
  }

  function formatConfidence(confidence) {
    const numericConfidence = Number(confidence);
    if (!Number.isFinite(numericConfidence)) {
      return "n/a";
    }
    return numericConfidence.toFixed(2);
  }

  function formatDebugValue(value) {
    if (Array.isArray(value)) {
      return value
        .map((item, index) => {
          if (item && typeof item === "object" && "probability" in item) {
            return `rank ${index + 1}: ${formatConfidence(item.probability)}`;
          }
          return String(item);
        })
        .join(" / ");
    }
    if (typeof value === "number") {
      return Number.isInteger(value) ? String(value) : value.toFixed(3);
    }
    if (typeof value === "boolean") {
      return String(value);
    }
    return String(value);
  }

  function getDebugFields(debugItem) {
    const rawOutput = debugItem.raw_model_output ?? {};
    return [
      ["Inference mode", debugItem.inference_mode],
      ["Skipped reason", debugItem.skipped_reason],
      ["Raw model score", debugItem.raw_confidence],
      ["Confidence source", debugItem.confidence_source],
      ["Feature type", debugItem.feature_type],
      ["Buffer size", debugItem.buffer_size],
      ["Predicted class index", debugItem.predicted_class_index],
      ["Mapped pattern", debugItem.mapped_pattern_category],
      ["Lighting score", debugItem.lighting_score],
      ["Upper motion", debugItem.upper_motion],
      ["Lower motion", debugItem.lower_motion],
      ["Global motion", debugItem.global_motion],
      ["Mouth motion", debugItem.mouth_motion],
      ["Eyebrow/eye motion", debugItem.eyebrow_eye_motion],
      ["Dominant region", debugItem.dominant_region],
      ["Facial score", debugItem.facial_response_score],
      ["Audio score", debugItem.audio_response_score],
      ["Local motion score", debugItem.local_motion_score],
      ["Spike score", debugItem.temporal_spike_score],
      ["Region score", debugItem.region_specificity_score],
      ["Energy change", debugItem.energy_change_score],
      ["Spectral change", debugItem.pitch_or_spectral_change_score],
      ["Pause score", debugItem.pause_or_silence_score],
      ["Speech mouth motion", debugItem.speech_related_mouth_motion],
      ["Normal voice activity", debugItem.normal_voice_activity],
      ["Matched speaker", debugItem.matched_speaker ?? debugItem.speaker_label],
      ["Speaker match status", debugItem.speaker_match_status],
      ["Speaker match confidence", debugItem.speaker_match_confidence],
      ["Investigator score", debugItem.investigator_score ?? debugItem.investigator_similarity],
      ["Interviewee score", debugItem.interviewee_score ?? debugItem.interviewee_similarity],
      ["Score gap", debugItem.score_gap],
      ["Exclusion reason", debugItem.exclusion_reason],
      ["Fusion candidate", debugItem.fusion_candidate],
      ["Fusion skipped reason", debugItem.fusion_skipped_reason],
      ["Final live label", debugItem.final_live_label],
      ["Warning", debugItem.debug_warning],
      ["Facial trigger", debugItem.facial_trigger_reason],
      ["Estimated facial peak index", debugItem.facial_apex_index],
      ["Facial top probabilities", debugItem.facial_top3],
      ["Facial machine", rawOutput.selected_machine_mode ?? rawOutput.requested_machine_mode],
      ["Model family", rawOutput.selected_model_family],
      ["Unique capture FPS", rawOutput.actual_unique_capture_fps],
      ["Target sampling FPS", rawOutput.target_sampling_fps],
      ["Landmark processing FPS", rawOutput.effective_landmark_processing_fps],
      ["Detector processing FPS", rawOutput.effective_detector_processing_fps],
      ["Required processing FPS", rawOutput.processing_rate_requirement_fps],
      ["Sustained capture slowdown", rawOutput.sustained_frame_rate_degradation],
      ["Sustained processing slowdown", rawOutput.sustained_processing_rate_degradation],
      ["Configuration locked", rawOutput.configuration_locked],
      ["Frame-rate status", rawOutput.selection_status],
      ["New unique frames", rawOutput.new_unique_frames],
      ["Missing-face frames", rawOutput.missing_face_frames],
      [
        "Voice detector state",
        debugItem.audio_vad_state ? getReadableVadState(debugItem.audio_vad_state) : "",
      ],
      ["Background audio level", debugItem.audio_noise_floor],
      ["Voice segment duration", debugItem.audio_segment_duration],
    ].filter(([, value]) => value !== null && value !== undefined && value !== "");
  }

  function getDebugSummary(debugItem) {
    const source = formatSignalSource(debugItem.marker_type);
    const result = debugItem.skipped_reason
      ? `skipped: ${debugItem.skipped_reason}`
      : "checked";
    const confidence =
      debugItem.raw_confidence !== null && debugItem.raw_confidence !== undefined
        ? ` (${formatConfidence(debugItem.raw_confidence)})`
        : "";
    return `${source} - ${result}${confidence}`;
  }

  function getSpeakerProfiles() {
    try {
      return JSON.parse(
        window.sessionStorage.getItem(
          `${SPEAKER_ENROLLMENT_STORAGE_PREFIX}:session:${sessionId}`,
        ) ?? "{}",
      );
    } catch {
      return {};
    }
  }

  function handleStartSession() {
    if (!session || session.is_archived || session.status === "completed") return;
    if (window.sessionStorage.getItem(`recording-consent:${sessionId}`) !== "confirmed") {
      navigate(`/interview/setup/${encodeURIComponent(session.case_id)}?sessionId=${encodeURIComponent(sessionId)}`, { replace: true });
      return;
    }
    setIsUpdatingStatus(true);
    setActionMessage("");
    setActionError("");

    initializeMedia()
      .then((streams) => {
        return updateSessionStatus(sessionId, "in_progress").then((updatedSession) => {
          armAudioDetection();
          startSessionRecording(streams.primary, streams.interviewee);
          return updatedSession;
        });
      })
      .then((updatedSession) => {
        setSession((currentSession) => ({
          ...currentSession,
          ...updatedSession,
        }));
        isTimerRunningRef.current = true;
        setIsTimerRunning(true);
        setActionMessage("Session started.");
      })
      .catch((error) => {
        setActionError(error.message);
      })
      .finally(() => {
        setIsUpdatingStatus(false);
      });
  }

  function handlePauseSession() {
    disarmAudioDetection("Microphone initialized");
    isTimerRunningRef.current = false;
    setIsTimerRunning(false);
    pauseSessionRecording();
    resetVisualCandidateBuffer();
    flushQueuedAudioSegment();
    setActionMessage("Session paused. Captured speech continues saving in the background.");
  }

  function resetVisualCandidateBuffer() {
    frameBufferRef.current = [];
    frameTimestampBufferRef.current = [];
    frameCaptureStatsRef.current = {
      firstCaptureAt: null,
      lastCaptureAt: null,
      lastSourceTime: null,
      capturedFrames: 0,
      duplicateFrames: 0,
      estimatedDroppedFrames: 0,
    };
    setFrameBufferCount(0);
  }

  async function handleEndSession() {
    setIsUpdatingStatus(true);
    setActionMessage("");
    setActionError("");
    disarmAudioDetection("stopped");
    isTimerRunningRef.current = false;
    setIsTimerRunning(false);
    const recordingUploadPromise = stopAndUploadSessionRecording();
    stopMediaTracks();

    try {
      setActionMessage("Saving captured speech and session recording...");
      const [, recordingResponse] = await Promise.all([
        waitForAudioQueueToDrain(),
        recordingUploadPromise,
      ]);
      const updatedSession = await updateSessionStatus(sessionId, "completed");
      setSession((currentSession) => ({
        ...currentSession,
        ...updatedSession,
      }));
      setActionMessage(
        recordingResponse?.video_available
          ? "Session completed. Recording and captured speech were saved."
          : "Session completed. Captured speech was saved.",
      );
      navigate(`/sessions/${sessionId}/post-session`);
    } catch (error) {
      setActionError(error.message);
    } finally {
      setIsUpdatingStatus(false);
    }
  }

  function initializeMedia() {
    if (mediaStreamRef.current) {
      return Promise.resolve({
        primary: mediaStreamRef.current,
        interviewee: intervieweeAudioStreamRef.current,
      });
    }
    if (mediaInitPromiseRef.current) {
      return mediaInitPromiseRef.current;
    }

    if (!navigator.mediaDevices?.getUserMedia) {
      const error = new Error("Camera and microphone access is not available.");
      setPermissionStatus("unavailable");
      setPermissionError(error.message);
      return Promise.reject(error);
    }

    setPermissionStatus("requesting");
    setPermissionError("");

    const selectedCameraId = window.localStorage.getItem(SELECTED_CAMERA_STORAGE_KEY) ?? "";
    const audioMode = window.localStorage.getItem(AUDIO_MODE_STORAGE_KEY) ?? "single";
    const investigatorMicrophoneId =
      window.localStorage.getItem(SELECTED_INVESTIGATOR_MICROPHONE_STORAGE_KEY) ??
      window.localStorage.getItem(LEGACY_SELECTED_MICROPHONE_STORAGE_KEY) ??
      "";
    const intervieweeMicrophoneId =
      window.localStorage.getItem(SELECTED_INTERVIEWEE_MICROPHONE_STORAGE_KEY) ?? "";
    if (
      audioMode === "dual" &&
      (!investigatorMicrophoneId ||
        !intervieweeMicrophoneId ||
        investigatorMicrophoneId === intervieweeMicrophoneId)
    ) {
      const error = new Error(
        "Dual microphone mode needs two different microphones. Return to interview setup to select them.",
      );
      setPermissionStatus("unavailable");
      setPermissionError(error.message);
      return Promise.reject(error);
    }
    const videoConstraint = {
      width: { ideal: 1280 },
      height: { ideal: 720 },
      frameRate: { ideal: 30, max: 30 },
      ...(selectedCameraId ? { deviceId: { exact: selectedCameraId } } : {}),
    };
    const buildAudioConstraint = (deviceId) => ({
      echoCancellation: false,
      noiseSuppression: false,
      autoGainControl: true,
      ...(deviceId ? { deviceId: { exact: deviceId } } : {}),
    });

    const primaryRequest = navigator.mediaDevices.getUserMedia({
        video: videoConstraint,
        audio: buildAudioConstraint(investigatorMicrophoneId),
      });
    const intervieweeRequest =
      audioMode === "dual"
        ? navigator.mediaDevices.getUserMedia({
            video: false,
            audio: buildAudioConstraint(intervieweeMicrophoneId),
          })
        : Promise.resolve(null);

    mediaInitPromiseRef.current = Promise.all([primaryRequest, intervieweeRequest])
      .then(([primaryStream, intervieweeStream]) => {
        mediaStreamRef.current = primaryStream;
        intervieweeAudioStreamRef.current = intervieweeStream;
        setMediaStream(primaryStream);
        setPermissionStatus("granted");
        if (audioMode === "dual") {
          startAudioRecorder("investigator", primaryStream);
          startAudioRecorder("interviewee", intervieweeStream);
        } else {
          setAudioCaptureStatus((currentStatus) => ({
            ...currentStatus,
            investigator: "Shared microphone mode",
          }));
          startAudioRecorder("interviewee", primaryStream);
        }
        return {
          primary: primaryStream,
          interviewee: intervieweeStream,
        };
      })
      .catch((error) => {
        setPermissionStatus("denied");
        setPermissionError(error.message);
        throw error;
      })
      .finally(() => {
        mediaInitPromiseRef.current = null;
      });
    return mediaInitPromiseRef.current;
  }

  function stopMediaTracks() {
    audioDetectionArmedRef.current = false;
    stopAudioRecorder();
    stopFaceLandmarkOverlay();
    resetVisualCandidateBuffer();
    const activeStream = mediaStreamRef.current;
    activeStream?.getTracks().forEach((track) => track.stop());
    intervieweeAudioStreamRef.current?.getTracks().forEach((track) => track.stop());
    mediaStreamRef.current = null;
    intervieweeAudioStreamRef.current = null;
    setMediaStream(null);
  }

  function getSupportedRecordingMimeType() {
    if (!window.MediaRecorder) {
      return "";
    }
    const mimeTypes = [
      "video/webm;codecs=vp8,opus",
      "video/webm;codecs=vp9,opus",
      "video/webm",
    ];
    return mimeTypes.find((mimeType) => MediaRecorder.isTypeSupported(mimeType)) ?? "";
  }

  function buildRecordingStream(primaryStream, intervieweeStream) {
    if (!intervieweeStream) {
      return primaryStream;
    }
    const AudioContextClass = window.AudioContext || window.webkitAudioContext;
    if (!AudioContextClass) {
      return primaryStream;
    }
    const audioContext = new AudioContextClass();
    const destination = audioContext.createMediaStreamDestination();
    [primaryStream, intervieweeStream].forEach((stream) => {
      if (stream?.getAudioTracks().length) {
        audioContext.createMediaStreamSource(stream).connect(destination);
      }
    });
    recordingMixContextRef.current = audioContext;
    return new MediaStream([
      ...primaryStream.getVideoTracks(),
      ...destination.stream.getAudioTracks(),
    ]);
  }

  function startSessionRecording(primaryStream, intervieweeStream) {
    if (!window.MediaRecorder) {
      setActionMessage("Session recording is not available in this browser.");
      return;
    }

    if (sessionRecordingRef.current?.state === "paused") {
      sessionRecordingRef.current.resume();
      return;
    }

    if (sessionRecordingRef.current?.state === "recording") {
      return;
    }

    try {
      if (sessionRecordingChunksRef.current.length === 0) {
        sessionRecordingChunksRef.current = [];
      }
      const mimeType = getSupportedRecordingMimeType();
      const recordingStream = buildRecordingStream(primaryStream, intervieweeStream);
      const recorder = new MediaRecorder(
        recordingStream,
        mimeType ? { mimeType } : undefined,
      );
      recorder.ondataavailable = (event) => {
        if (event.data?.size > 0) {
          sessionRecordingChunksRef.current.push(event.data);
        }
      };
      recorder.start(1000);
      sessionRecordingRef.current = recorder;
    } catch (error) {
      sessionRecordingRef.current = null;
      sessionRecordingChunksRef.current = [];
      setActionMessage(`Session recording unavailable: ${error.message}`);
    }
  }

  function pauseSessionRecording() {
    const recorder = sessionRecordingRef.current;
    if (recorder?.state === "recording") {
      recorder.pause();
    }
  }

  function stopAndUploadSessionRecording() {
    const recorder = sessionRecordingRef.current;
    if (!recorder) {
      return Promise.resolve(null);
    }

    return new Promise((resolve, reject) => {
      const uploadRecording = () => {
        const recordingBlob = new Blob(sessionRecordingChunksRef.current, {
          type: recorder.mimeType || "video/webm",
        });
        sessionRecordingRef.current = null;
        sessionRecordingChunksRef.current = [];
        recordingMixContextRef.current?.close();
        recordingMixContextRef.current = null;
        if (recordingBlob.size === 0) {
          resolve(null);
          return;
        }
        uploadSessionRecording(sessionId, recordingBlob).then(resolve).catch(reject);
      };

      recorder.onstop = uploadRecording;
      recorder.onerror = (event) => {
        sessionRecordingRef.current = null;
        sessionRecordingChunksRef.current = [];
        recordingMixContextRef.current?.close();
        recordingMixContextRef.current = null;
        reject(new Error(event.error?.message ?? "Session recording failed"));
      };

      if (recorder.state === "inactive") {
        uploadRecording();
        return;
      }
      recorder.stop();
    });
  }

  function startAudioRecorder(role, stream) {
    try {
      const AudioContextClass = window.AudioContext || window.webkitAudioContext;
      if (!AudioContextClass) {
        setAudioCaptureStatus((currentStatus) => ({
          ...currentStatus,
          [role]: "Audio capture unavailable",
        }));
        return;
      }

      const audioContext = new AudioContextClass();
      audioContext.resume();
      const source = audioContext.createMediaStreamSource(stream);
      const processor = audioContext.createScriptProcessor(
        AUDIO_PROCESSOR_BUFFER_SIZE,
        1,
        1,
      );

      audioVadRef.current[role] = createInitialAudioVadState(audioContext.sampleRate);
      processor.onaudioprocess = (event) => handleAudioProcess(role, event);
      source.connect(processor);
      processor.connect(audioContext.destination);

      audioRecorderRef.current[role] = {
        state: "recording",
        kind: "web_audio_vad",
        audioContext,
        source,
        processor,
      };
      setAudioCaptureStatus((currentStatus) => ({
        ...currentStatus,
        [role]: "Listening in the background",
      }));
      setAudioVadDebug((currentDebug) => ({
        ...currentDebug,
        [role]: {
          audio_vad_state: "audio_initialized",
          noise_floor: null,
          start_threshold: AUDIO_MIN_ABS_START_RMS,
          current_rms: null,
          audio_segment_duration: null,
          last_audio_backend_reason: null,
        },
      }));
    } catch (error) {
      setAudioCaptureStatus((currentStatus) => ({
        ...currentStatus,
        [role]: `Audio capture unavailable: ${error.message}`,
      }));
    }
  }

  function stopAudioRecorder() {
    Object.values(audioRecorderRef.current).forEach(({ processor, source, audioContext }) => {
      processor?.disconnect();
      source?.disconnect();
      audioContext?.close();
    });
    audioRecorderRef.current = {};
    audioVadRef.current = {};
    setAudioCaptureStatus({ investigator: "stopped", interviewee: "stopped" });
  }

  function armAudioDetection() {
    Object.keys(audioRecorderRef.current).forEach((role) => {
      const recorder = audioRecorderRef.current[role];
      const sampleRate = recorder?.audioContext?.sampleRate ?? 44100;
      recorder?.audioContext?.resume?.();
      audioVadRef.current[role] = createInitialAudioVadState(sampleRate);
    });
    audioDetectionArmedRef.current = true;
    setAudioCaptureStatus((currentStatus) => ({
      ...currentStatus,
      investigator:
        Object.keys(audioRecorderRef.current).length > 1
          ? "Listening in the background"
          : "Shared microphone mode",
      interviewee: "Listening in the background",
    }));
    setAudioVadDebug((currentDebug) => ({
      ...currentDebug,
      investigator: {
        ...currentDebug.investigator,
        audio_vad_state:
          Object.keys(audioRecorderRef.current).length > 1
            ? "waiting_for_voice"
            : "audio_initialized",
        noise_floor: null,
        start_threshold: AUDIO_MIN_ABS_START_RMS,
        current_rms: null,
        audio_segment_duration: null,
        last_audio_backend_reason: null,
      },
      interviewee: {
        ...currentDebug.interviewee,
        audio_vad_state: "waiting_for_voice",
        noise_floor: null,
        start_threshold: AUDIO_MIN_ABS_START_RMS,
        current_rms: null,
        audio_segment_duration: null,
        last_audio_backend_reason: null,
      },
    }));
  }

  function disarmAudioDetection(statusMessage = "Microphones ready") {
    audioDetectionArmedRef.current = false;
    Object.keys(audioRecorderRef.current).forEach((role) => {
      const sampleRate = audioRecorderRef.current[role]?.audioContext?.sampleRate ?? 44100;
      audioVadRef.current[role] = createInitialAudioVadState(sampleRate);
    });
    setAudioCaptureStatus((currentStatus) => ({
      ...currentStatus,
      investigator:
        Object.keys(audioRecorderRef.current).length > 1 ? statusMessage : "Shared microphone mode",
      interviewee: statusMessage,
    }));
    setAudioVadDebug((currentDebug) => ({
      ...currentDebug,
      investigator: {
        ...currentDebug.investigator,
        audio_vad_state: statusMessage === "stopped" ? "not_started" : "audio_initialized",
        noise_floor: null,
        start_threshold: AUDIO_MIN_ABS_START_RMS,
        audio_segment_duration: null,
      },
      interviewee: {
        ...currentDebug.interviewee,
        audio_vad_state: statusMessage === "stopped" ? "not_started" : "audio_initialized",
        noise_floor: null,
        start_threshold: AUDIO_MIN_ABS_START_RMS,
        audio_segment_duration: null,
      },
    }));
  }

  function createInitialAudioVadState(sampleRate) {
    const chunkSeconds = AUDIO_PROCESSOR_BUFFER_SIZE / sampleRate;
    return {
      sampleRate,
      chunkSeconds,
      isSpeaking: false,
      speechChunks: [],
      speechSampleCount: 0,
      preRollChunks: [],
      preRollSampleCount: 0,
      silenceSeconds: 0,
      noiseRmsValues: [],
      rmsHistory: [],
      noiseFloor: 0.003,
      startThreshold: AUDIO_MIN_ABS_START_RMS,
      endThreshold: 0.0048,
    };
  }

  function handleAudioProcess(role, event) {
    const vadState = audioVadRef.current[role];
    if (!vadState) {
      return;
    }

    const input = event.inputBuffer.getChannelData(0);
    const chunk = new Float32Array(input);
    const currentRms = calculateAudioRms(chunk);

    if (!audioDetectionArmedRef.current) {
      setAudioVadDebug((currentDebug) => ({
        ...currentDebug,
        [role]: {
          ...currentDebug[role],
          audio_vad_state: "audio_initialized",
          current_rms: Number(currentRms.toFixed(5)),
        },
      }));
      return;
    }

    vadState.rmsHistory = [...vadState.rmsHistory, currentRms].slice(-10);
    const smoothedRms = average(vadState.rmsHistory);

    if (!vadState.isSpeaking) {
      appendPreRollChunk(vadState, chunk);
      const minimumCalibrationChunks = Math.ceil(
        AUDIO_INITIAL_CALIBRATION_SECONDS / vadState.chunkSeconds,
      );
      if (vadState.noiseRmsValues.length < minimumCalibrationChunks) {
        updateNoiseFloor(vadState, currentRms);
        vadState.startThreshold = Math.max(
          vadState.noiseFloor * AUDIO_START_MULTIPLIER,
          AUDIO_MIN_ABS_START_RMS,
        );
        vadState.endThreshold = Math.max(
          vadState.noiseFloor * AUDIO_END_MULTIPLIER,
          vadState.noiseFloor + 0.002,
        );
        setAudioCaptureStatus((currentStatus) => ({
          ...currentStatus,
          [role]: "Calibrating microphone",
        }));
        updateAudioVadDebug(role, vadState, currentRms, "calibrating_background_audio");
        return;
      }

      vadState.startThreshold = Math.max(
        vadState.noiseFloor * AUDIO_START_MULTIPLIER,
        AUDIO_MIN_ABS_START_RMS,
      );
      vadState.endThreshold = Math.max(
        vadState.noiseFloor * AUDIO_END_MULTIPLIER,
        vadState.noiseFloor + 0.002,
      );

      if (smoothedRms >= vadState.startThreshold) {
        vadState.isSpeaking = true;
        vadState.speechChunks = [...vadState.preRollChunks, chunk];
        vadState.speechSampleCount =
          vadState.preRollSampleCount + chunk.length;
        vadState.silenceSeconds = 0;
        setAudioCaptureStatus((currentStatus) => ({
          ...currentStatus,
          [role]: "Capturing speech in the background",
        }));
        updateAudioVadDebug(role, vadState, currentRms, "recording_speech_segment");
      } else {
        updateNoiseFloor(vadState, currentRms);
        updateAudioVadDebug(role, vadState, currentRms, "waiting_for_voice");
      }
      return;
    }

    vadState.speechChunks.push(chunk);
    vadState.speechSampleCount += chunk.length;
    const segmentDuration = vadState.speechSampleCount / vadState.sampleRate;

    if (smoothedRms < vadState.endThreshold) {
      vadState.silenceSeconds += vadState.chunkSeconds;
    } else {
      vadState.silenceSeconds = 0;
    }

    updateAudioVadDebug(role, vadState, currentRms, "recording_speech_segment", segmentDuration);

    if (
      vadState.silenceSeconds >= AUDIO_END_SILENCE_SECONDS ||
      segmentDuration >= AUDIO_MAX_SEGMENT_SECONDS
    ) {
      const speechAudio = concatenateFloat32Chunks(vadState.speechChunks);
      resetVadSpeechSegment(vadState, role);

      if (segmentDuration < AUDIO_MIN_SPEECH_SECONDS) {
        setAudioCaptureStatus((currentStatus) => ({
          ...currentStatus,
          [role]: "Short sound ignored",
        }));
        setAudioVadDebug((currentDebug) => ({
          ...currentDebug,
          [role]: {
            ...currentDebug[role],
            audio_vad_state: "skipped_silence_no_voice",
            audio_segment_duration: Number(segmentDuration.toFixed(3)),
            last_audio_backend_reason: "segment_too_short",
          },
        }));
        return;
      }

      setAudioCaptureStatus((currentStatus) => ({
        ...currentStatus,
        [role]: "Speech captured; checking in the background",
      }));
      const wavBlob = encodeWavBlob(speechAudio, vadState.sampleRate);
      blobToBase64(wavBlob)
        .then((base64Audio) => {
          queueAudioSegment(role, base64Audio, elapsedSecondsRef.current);
          return flushQueuedAudioSegment();
        })
        .catch((error) => {
          setAudioCaptureStatus((currentStatus) => ({
            ...currentStatus,
            [role]: `Audio capture issue: ${error.message}`,
          }));
          setAudioVadDebug((currentDebug) => ({
            ...currentDebug,
            [role]: {
              ...currentDebug[role],
              last_audio_backend_reason: error.message,
            },
          }));
        });
    }
  }

  function updateNoiseFloor(vadState, currentRms) {
    const maxCalibrationChunks = Math.ceil(CALIBRATION_SECONDS / vadState.chunkSeconds);
    const maxNoiseSamples = Math.max(maxCalibrationChunks, AUDIO_NOISE_HISTORY_LIMIT);
    vadState.noiseRmsValues = [
      ...vadState.noiseRmsValues,
      currentRms,
    ].slice(-maxNoiseSamples);

    const quietRmsValues = [...vadState.noiseRmsValues].sort((a, b) => a - b);
    if (quietRmsValues.length === 0) {
      return;
    }

    const lowerPercentileIndex = Math.min(
      quietRmsValues.length - 1,
      Math.floor(quietRmsValues.length * 0.35),
    );
    vadState.noiseFloor = Math.max(0.001, quietRmsValues[lowerPercentileIndex]);
  }

  function updateAudioVadDebug(role, vadState, currentRms, vadStatus, segmentDuration = null) {
    setAudioVadDebug((currentDebug) => ({
      ...currentDebug,
      [role]: {
        ...currentDebug[role],
        audio_vad_state: vadStatus,
        noise_floor: Number(vadState.noiseFloor.toFixed(5)),
        start_threshold: Number(vadState.startThreshold.toFixed(5)),
        current_rms: Number(currentRms.toFixed(5)),
        audio_segment_duration:
          segmentDuration === null
            ? currentDebug[role].audio_segment_duration
            : Number(segmentDuration.toFixed(3)),
      },
    }));
  }

  function appendPreRollChunk(vadState, chunk) {
    vadState.preRollChunks.push(chunk);
    vadState.preRollSampleCount += chunk.length;
    const maxPreRollSamples = Math.round(AUDIO_PRE_ROLL_SECONDS * vadState.sampleRate);
    while (
      vadState.preRollChunks.length > 0 &&
      vadState.preRollSampleCount > maxPreRollSamples
    ) {
      const removedChunk = vadState.preRollChunks.shift();
      vadState.preRollSampleCount -= removedChunk.length;
    }
  }

  function resetVadSpeechSegment(vadState, role) {
    vadState.isSpeaking = false;
    vadState.speechChunks = [];
    vadState.speechSampleCount = 0;
    vadState.silenceSeconds = 0;
    setAudioCaptureStatus((currentStatus) => ({
      ...currentStatus,
      [role]: "Listening in the background",
    }));
  }

  function calculateAudioRms(audio) {
    if (!audio.length) {
      return 0;
    }
    let sum = 0;
    for (let index = 0; index < audio.length; index += 1) {
      sum += audio[index] * audio[index];
    }
    return Math.sqrt(sum / audio.length);
  }

  function average(values) {
    if (values.length === 0) {
      return 0;
    }
    return values.reduce((sum, value) => sum + value, 0) / values.length;
  }

  function concatenateFloat32Chunks(chunks) {
    const totalLength = chunks.reduce((sum, chunk) => sum + chunk.length, 0);
    const output = new Float32Array(totalLength);
    let offset = 0;
    chunks.forEach((chunk) => {
      output.set(chunk, offset);
      offset += chunk.length;
    });
    return output;
  }

  function encodeWavBlob(samples, sampleRate) {
    const buffer = new ArrayBuffer(44 + samples.length * 2);
    const view = new DataView(buffer);
    writeAscii(view, 0, "RIFF");
    view.setUint32(4, 36 + samples.length * 2, true);
    writeAscii(view, 8, "WAVE");
    writeAscii(view, 12, "fmt ");
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true);
    view.setUint16(22, 1, true);
    view.setUint32(24, sampleRate, true);
    view.setUint32(28, sampleRate * 2, true);
    view.setUint16(32, 2, true);
    view.setUint16(34, 16, true);
    writeAscii(view, 36, "data");
    view.setUint32(40, samples.length * 2, true);

    let offset = 44;
    for (let index = 0; index < samples.length; index += 1) {
      const clampedSample = Math.max(-1, Math.min(1, samples[index]));
      view.setInt16(
        offset,
        clampedSample < 0 ? clampedSample * 0x8000 : clampedSample * 0x7fff,
        true,
      );
      offset += 2;
    }

    return new Blob([view], { type: "audio/wav" });
  }

  function writeAscii(view, offset, value) {
    for (let index = 0; index < value.length; index += 1) {
      view.setUint8(offset + index, value.charCodeAt(index));
    }
  }

  function blobToBase64(blob) {
    return new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onloadend = () => resolve(reader.result);
      reader.onerror = reject;
      reader.readAsDataURL(blob);
    });
  }

  function startFaceLandmarkOverlay() {
    const video = videoRef.current;
    if (!video) {
      return;
    }

    try {
      const faceMesh = new FaceMesh({
        locateFile: (file) => `/mediapipe/face_mesh/${file}`,
      });
      faceMesh.setOptions({
        maxNumFaces: 1,
        refineLandmarks: true,
        minDetectionConfidence: 0.5,
        minTrackingConfidence: 0.5,
      });
      faceMesh.onResults((results) => {
        if (faceMeshRef.current === faceMesh) drawLandmarkResults(results);
      });
      faceMeshRef.current = faceMesh;
      setLandmarkStatus("starting");
      runFaceLandmarkLoop();
    } catch (error) {
      setLandmarkStatus(`unavailable: ${error.message}`);
    }
  }

  function stopFaceLandmarkOverlay() {
    if (faceMeshAnimationRef.current) {
      window.cancelAnimationFrame(faceMeshAnimationRef.current);
      faceMeshAnimationRef.current = null;
    }
    if (faceMeshRef.current) {
      faceMeshRef.current.close();
      faceMeshRef.current = null;
    }
    faceMeshProcessingRef.current = false;
    clearLandmarkCanvas();
  }

  function runFaceLandmarkLoop() {
    const video = videoRef.current;
    const faceMesh = faceMeshRef.current;

    if (!video || !faceMesh) {
      return;
    }

    let lastVideoTime = -1;
    const detectFrame = () => {
      if (faceMeshRef.current !== faceMesh) return;
      if (
        video.readyState >= 2 &&
        !faceMeshProcessingRef.current &&
        video.currentTime !== lastVideoTime
      ) {
        lastVideoTime = video.currentTime;
        faceMeshProcessingRef.current = true;
        faceMesh
          .send({ image: video })
          .catch((error) => {
            if (faceMeshRef.current === faceMesh) {
              clearLandmarkCanvas();
              setLandmarkStatus(`unavailable: ${error.message}`);
              setOverlayDebug((currentDebug) => ({
                ...currentDebug,
                face_detected: false,
                landmark_count: 0,
              }));
            }
          })
          .finally(() => {
            if (faceMeshRef.current === faceMesh) faceMeshProcessingRef.current = false;
          });
      }

      if (faceMeshRef.current) {
        faceMeshAnimationRef.current = window.requestAnimationFrame(detectFrame);
      }
    };

    faceMeshAnimationRef.current = window.requestAnimationFrame(detectFrame);
  }

  function drawLandmarkResults(results) {
    const canvas = landmarkCanvasRef.current;
    const video = videoRef.current;
    if (!canvas || !video) {
      return;
    }

    const imageRect = syncLandmarkCanvasSize();

    const context = canvas.getContext("2d");
    if (!context) {
      return;
    }

    clearLandmarkCanvas();
    const landmarks = results.multiFaceLandmarks?.[0] ?? [];
    if (!imageRect || landmarks.length === 0) {
      setLandmarkStatus("tracking: no face found");
      setOverlayDebug((currentDebug) => ({
        ...currentDebug,
        face_detected: false,
        landmark_count: 0,
        last_detection_time: new Date().toLocaleTimeString(),
      }));
      return;
    }

    drawFullFaceLandmarks(context, landmarks, imageRect);
    setLandmarkStatus(`tracking: ${landmarks.length} points`);
    setOverlayDebug((currentDebug) => ({
      ...currentDebug,
      face_detected: true,
      landmark_count: landmarks.length,
      last_detection_time: new Date().toLocaleTimeString(),
    }));
  }

  function syncLandmarkCanvasSize() {
    const canvas = landmarkCanvasRef.current;
    const video = videoRef.current;
    if (!canvas || !video) {
      return null;
    }

    const rect = video.getBoundingClientRect();
    const { width, height } = rect;
    const pixelRatio = window.devicePixelRatio || 1;
    const canvasWidth = Math.round(width * pixelRatio);
    const canvasHeight = Math.round(height * pixelRatio);

    if (canvas.width !== canvasWidth || canvas.height !== canvasHeight) {
      canvas.width = canvasWidth;
      canvas.height = canvasHeight;
    }

    canvas.style.width = `${width}px`;
    canvas.style.height = `${height}px`;

    const context = canvas.getContext("2d");
    if (context) {
      setLandmarkCanvasDrawScale(context);
    }

    setOverlayDebug((currentDebug) => {
      const nextDebug = {
        videoWidth: video.videoWidth || 0,
        videoHeight: video.videoHeight || 0,
        canvasWidth,
        canvasHeight,
        clientWidth: width,
        clientHeight: height,
        mirrored: VIDEO_MIRRORED,
        overlay_affects_inference: LANDMARK_OVERLAY_AFFECTS_INFERENCE,
        face_detected: currentDebug.face_detected,
        landmark_count: currentDebug.landmark_count,
        last_detection_time: currentDebug.last_detection_time,
      };
      if (JSON.stringify(currentDebug) === JSON.stringify(nextDebug)) {
        return currentDebug;
      }
      return nextDebug;
    });

    return getContainedVideoRect(width, height, video.videoWidth, video.videoHeight);
  }

  function drawFullFaceLandmarks(context, landmarks, { left, top, width, height }) {
    setLandmarkCanvasDrawScale(context);
    landmarks.forEach((landmark, index) => {
      if (
        !EYEBROW_LANDMARKS.has(index) &&
        !EYE_LANDMARKS.has(index) &&
        !MOUTH_LANDMARKS.has(index)
      ) {
        return;
      }
      if (
        !Number.isFinite(landmark.x) ||
        !Number.isFinite(landmark.y) ||
        landmark.x < 0 ||
        landmark.x > 1 ||
        landmark.y < 0 ||
        landmark.y > 1
      ) {
        return;
      }
      const x = left + (VIDEO_MIRRORED ? 1 - landmark.x : landmark.x) * width;
      const y = top + landmark.y * height;
      if (EYEBROW_LANDMARKS.has(index)) {
        context.fillStyle = "yellow";
      } else if (EYE_LANDMARKS.has(index)) {
        context.fillStyle = "cyan";
      } else {
        context.fillStyle = "lime";
      }
      context.beginPath();
      context.arc(x, y, 1, 0, Math.PI * 2);
      context.fill();
    });
  }

  function setLandmarkCanvasDrawScale(context) {
    const pixelRatio = window.devicePixelRatio || 1;
    context.setTransform(pixelRatio, 0, 0, pixelRatio, 0, 0);
  }

  function clearLandmarkCanvas() {
    const canvas = landmarkCanvasRef.current;
    const context = canvas?.getContext("2d");
    if (!canvas || !context) {
      return;
    }
    context.setTransform(1, 0, 0, 1, 0, 0);
    context.clearRect(0, 0, canvas.width, canvas.height);
    setLandmarkCanvasDrawScale(context);
  }

  function captureFrameImage(width = null) {
    const video = videoRef.current;
    if (!video || !video.videoWidth || !video.videoHeight) {
      return null;
    }

    const canvas = document.createElement("canvas");
    canvas.width = width ?? video.videoWidth;
    canvas.height = width
      ? Math.round((video.videoHeight / video.videoWidth) * width)
      : video.videoHeight;
    const context = canvas.getContext("2d");
    if (!context) {
      return null;
    }

    context.drawImage(video, 0, 0, canvas.width, canvas.height);
    return canvas.toDataURL("image/jpeg", 0.6);
  }

  function handleAddMarker(event) {
    event.preventDefault();
    setIsSubmittingMarker(true);
    setActionMessage("");
    setActionError("");

    createQuestionMarker(sessionId, {
      timestamp: elapsedSeconds,
      question_text: markerText,
      tag: markerTag || null,
    })
      .then((createdMarker) => {
        setActionMessage(`Added question marker ${createdMarker.marker_id}.`);
        setMarkerText("");
        setMarkerTag("");
        return loadSessionData();
      })
      .catch((error) => {
        setActionError(error.message);
      })
      .finally(() => {
        setIsSubmittingMarker(false);
      });
  }

  function handleAddNote(event) {
    event.preventDefault();
    setIsSubmittingNote(true);
    setActionMessage("");
    setActionError("");

    createNote(sessionId, {
      timestamp: elapsedSeconds,
      note_text: noteText,
      related_event_id: null,
      created_by: "live_interview_review",
    })
      .then((createdNote) => {
        setActionMessage(`Added note ${createdNote.note_id}.`);
        setNoteText("");
        return loadSessionData();
      })
      .catch((error) => {
        setActionError(error.message);
      })
      .finally(() => {
        setIsSubmittingNote(false);
      });
  }

  const markers = session?.question_markers ?? [];
  const notes = session?.notes ?? [];
  const configuredAudioMode =
    window.localStorage.getItem(AUDIO_MODE_STORAGE_KEY) ?? "single";
  const cameraActive = Boolean(
    mediaStream
      ?.getVideoTracks()
      .some((track) => track.enabled && track.readyState === "live"),
  );
  const investigatorMicrophoneActive = Boolean(
    mediaStream
      ?.getAudioTracks()
      .some((track) => track.enabled && track.readyState === "live"),
  );
  const intervieweeMicrophoneActive =
    configuredAudioMode === "single"
      ? investigatorMicrophoneActive
      : Boolean(
          intervieweeAudioStreamRef.current
            ?.getAudioTracks()
            .some((track) => track.enabled && track.readyState === "live"),
        );
  const sessionRunStatus = isTimerRunning
    ? "running"
    : isSessionCompleted
      ? "completed"
      : "stopped";
  const backendStatus = isLoading
    ? "loading session"
    : errorMessage
      ? "error"
      : session
        ? "connected"
        : "not connected";
  const canControlSession = isSuperAdmin();
  const timelineDuration = Math.max(
    60,
    elapsedSeconds,
    ...events.map((event) => getStoredEventTime(event) || 0),
    ...liveMarkers.map((marker) => Number(marker.timestamp) || 0),
    ...markers.map((marker) => Number(marker.timestamp) || 0),
    ...notes.map((note) => Number(note.timestamp) || 0),
  );
  const rawTimelineItems = [
    ...events.map((event) => ({
      id: `stored-${event.event_id}`,
      scores: event.class_scores ?? [],
      type: getStoredEventSource(event),
      timestamp: getStoredEventTime(event),
    })),
    ...liveMarkers.map((marker, index) => ({
      id: `live-${marker.type}-${marker.timestamp}-${index}`,
      scores: marker.class_scores ?? [],
      type: marker.type,
      timestamp: Number(marker.timestamp) || 0,
    })),
    ...markers.map((marker) => ({
      id: marker.marker_id,
      type: "question",
      timestamp: Number(marker.timestamp) || 0,
    })),
    ...notes.map((note) => ({
      id: note.note_id,
      type: "note",
      timestamp: Number(note.timestamp) || 0,
    })),
  ];
  const timelineItems = assignTimelineLanes(rawTimelineItems);

  function getTimelineLeft(timestamp) {
    return `${Math.min(100, Math.max(0, (timestamp / timelineDuration) * 100))}%`;
  }

  function getTimelineMarkerClass(type) {
    if (type === "fusion" || type === "fused") {
      return "marker-fusion";
    }
    if (type === "facial") {
      return "marker-facial";
    }
    if (type === "audio" || type === "vocal") {
      return "marker-audio";
    }
    if (type === "question") {
      return "marker-question";
    }
    return "marker-note";
  }

  return (
    <AppShell>
      {isLoading && <p>Loading session...</p>}
      {errorMessage && <p role="alert">Could not load session: {errorMessage}</p>}
      {actionMessage && <p>{actionMessage}</p>}
      {actionError && <p role="alert">Action failed: {actionError}</p>}

      <div className="live-layout">
        <section className="figma-card live-left-card">
          <h1 className="figma-card-title live-title">LIVE INTERVIEW</h1>
          <p className="live-permission">
            Camera/microphone permission: {permissionStatus}
          </p>
          {permissionError && <p role="alert">Permission error: {permissionError}</p>}
          <div className="video-shell">
              <video
                ref={videoRef}
                autoPlay
                muted
                playsInline
                width="640"
                height="480"
                onLoadedMetadata={syncLandmarkCanvasSize}
                style={{
                  display: "block",
                  transform: VIDEO_MIRRORED ? "scaleX(-1)" : "none",
                }}
              />
              <canvas
                ref={landmarkCanvasRef}
                width="640"
                height="480"
                style={{
                  position: "absolute",
                  left: 0,
                  top: 0,
                  pointerEvents: "none",
                }}
              />
          </div>
          <div className="live-side-stack">
            <section className="compact-panel">
              <h3>Camera Check</h3>
              <p className="live-status-message">
                {overlayDebug.face_detected
                  ? "Face detected. Camera is ready for the interview."
                  : "Looking for a face. Keep the interviewee clearly within the camera frame."}
              </p>
              <details className="live-technical-details">
                <summary>Camera details</summary>
                <p>Tracking status: {landmarkStatus}</p>
                <p>Buffered frames: {frameBufferCount}</p>
              </details>
            </section>

            <section className="compact-panel">
              <h3>Audio Channels</h3>
              {configuredAudioMode === "dual" ? (
                ["investigator", "interviewee"].map((role) => {
                  const debug = audioVadDebug[role];
                  return (
                    <div className="live-audio-channel" key={role}>
                      <strong>{role === "investigator" ? "Investigator microphone" : "Interviewee microphone"}</strong>
                      <p>Status: {audioCaptureStatus[role]}</p>
                      <p className="audio-listening-status">{getReadableVadState(debug.audio_vad_state)}</p>
                      {renderAudioLevelBar("Background sound", debug.noise_floor, "background")}
                      {renderAudioLevelBar("Microphone level", debug.current_rms, "input")}
                    </div>
                  );
                })
              ) : (
                <div className="live-audio-channel">
                  <strong>Shared microphone</strong>
                  <p>Status: {audioCaptureStatus.interviewee}</p>
                  <p className="audio-listening-status">{getReadableVadState(audioVadDebug.interviewee.audio_vad_state)}</p>
                  {renderAudioLevelBar("Background sound", audioVadDebug.interviewee.noise_floor, "background")}
                  {renderAudioLevelBar("Microphone level", audioVadDebug.interviewee.current_rms, "input")}
                </div>
              )}
            </section>

            {canControlSession && (
              <div className="live-controls">
                <button
                  className="figma-button"
                  type="button"
                  disabled={isUpdatingStatus || isTimerRunning}
                  onClick={handleStartSession}
                >
                  START SESSION
                </button>
                <button
                  className="figma-button"
                  type="button"
                  disabled={isUpdatingStatus || !isTimerRunning}
                  onClick={handlePauseSession}
                >
                  PAUSE SESSION
                </button>
                <button
                  className="figma-button danger end-control"
                  disabled={isUpdatingStatus}
                  type="button"
                  onClick={handleEndSession}
                >
                  END SESSION
                </button>
              </div>
            )}
          </div>

          <div className="timeline-area">
            <div className="timeline-header">
              <h3>Session timeline</h3>
              <span className="timeline-time-readout">{formatElapsedTime(elapsedSeconds)}</span>
            </div>
            <div className="timeline-scale">
              <span>00:00</span>
              <div className="timeline-track">
                {timelineItems.map((item) => (
                  <ModelScoreMarker
                    scores={item.scores}
                    kind={item.type}
                    label={`${item.type === "audio" ? "Vocal" : item.type} marker at ${formatElapsedTime(item.timestamp)}`}
                    className={[
                      "timeline-marker",
                      getTimelineMarkerClass(item.type),
                      `timeline-lane-${item.lane}`,
                      item.compressed ? "timeline-marker-compressed" : "",
                    ].join(" ")}
                    key={item.id}
                    style={{ left: getTimelineLeft(item.timestamp) }}
                  />
                ))}
              </div>
              <span>{formatElapsedTime(timelineDuration)}</span>
            </div>
            <div className="timeline-legend">
              <span className="legend-item">
                <span className="legend-swatch marker-fusion" /> Combined
              </span>
              <span className="legend-item">
                <span className="legend-swatch marker-facial" /> Facial
              </span>
              <span className="legend-item">
                <span className="legend-swatch marker-audio" /> Vocal
              </span>
              <span className="legend-item">
                <span className="legend-swatch marker-question" /> Question
              </span>
              <span className="legend-item">
                <span className="legend-swatch marker-note" /> Note
              </span>
            </div>
          </div>
        </section>

        <aside className="live-right-stack">
          <section className="figma-card live-action-card">
            <h2>ADD QUESTION MARKER</h2>
            <p className="live-action-help">Save the current interview time with a short question or topic.</p>
            <form className="live-action-form" onSubmit={handleAddMarker}>
              <label>
                Question or topic
                <input
                  placeholder="Example: What happened next?"
                  required
                  value={markerText}
                  onChange={(event) => setMarkerText(event.target.value)}
                />
              </label>
              <label>
                Optional tag
                <input
                  placeholder="Example: follow-up"
                  value={markerTag}
                  onChange={(event) => setMarkerTag(event.target.value)}
                />
              </label>
              <button className="figma-button" type="submit" disabled={isSubmittingMarker}>
                {isSubmittingMarker ? "ADDING..." : "ADD MARKER AT TIMER"}
              </button>
            </form>
          </section>

          <section className="figma-card live-action-card">
            <h2>ADD NOTE</h2>
            <p className="live-action-help">Save a brief observation at the current interview time.</p>
            <form className="live-action-form" onSubmit={handleAddNote}>
              <label>
                Note
                <textarea
                  placeholder="Write a short note for later review"
                  required
                  rows="3"
                  value={noteText}
                  onChange={(event) => setNoteText(event.target.value)}
                />
              </label>
              <button className="figma-button" type="submit" disabled={isSubmittingNote}>
                {isSubmittingNote ? "ADDING..." : "ADD NOTE AT TIMER"}
              </button>
            </form>
          </section>

          <section className="figma-card session-status-card">
            <h2>SESSION STATUS</h2>
            <p>Timer: {formatElapsedTime(elapsedSeconds)}</p>
            <div className="session-status-dots" aria-label={`Backend ${backendStatus}`}>
              <span className={backendStatus === "connected" ? "status-dot ready" : "status-dot not-ready"} />
              <span>Backend</span>
            </div>
            <div className="session-status-dots" aria-label={`Camera ${cameraActive ? "working" : "not working"}`}>
              <span className={cameraActive ? "status-dot ready" : "status-dot not-ready"} />
              <span>Camera</span>
            </div>
            <div className="session-status-dots" aria-label={`Investigator microphone ${investigatorMicrophoneActive ? "working" : "not working"}`}>
              <span className={investigatorMicrophoneActive ? "status-dot ready" : "status-dot not-ready"} />
              <span>{configuredAudioMode === "dual" ? "Investigator microphone" : "Shared microphone"}</span>
            </div>
            <div className="session-status-dots" aria-label={`Interviewee microphone ${intervieweeMicrophoneActive ? "working" : "not working"}`}>
              <span className={intervieweeMicrophoneActive ? "status-dot ready" : "status-dot not-ready"} />
              <span>{configuredAudioMode === "dual" ? "Interviewee microphone" : "Speaker matching"}</span>
            </div>
          </section>
        </aside>
      </div>

      <section className="figma-card live-feed">
        <h2>LIVE SIGNAL</h2>
        <p className="live-signal-caution">
          Facial movement categories are machine estimates from the training
          dataset. They can be wrong and do not establish a person’s emotion,
          intent, credibility, or any conclusion.
        </p>
        {liveMarkers.length === 0 && <p>No live signal markers yet.</p>}
        <ul className="signal-feed-list">
          {liveMarkers.map((marker, index) => (
            <li key={`${marker.timestamp}-${marker.type}-${index}`}>
              [{formatSignalTimestamp(marker.timestamp)}]{" "}
              {formatSignalSource(marker.type)} {"\u2014"}{" "}
              {formatSignalLabel(marker.label)} ({formatConfidence(marker.confidence)})
            </li>
          ))}
        </ul>
        <details className="live-debug-details">
          <summary>Technical diagnostics (advanced) ({liveDebugMetadata.length})</summary>
          {liveDebugMetadata.length === 0 && <p>No debug metadata yet.</p>}
          <ul className="plain-list">
            {liveDebugMetadata.map((debugItem, index) => (
              <li key={`${debugItem.marker_type}-${index}`}>
                <details>
                  <summary>{getDebugSummary(debugItem)}</summary>
                  <dl>
                    {getDebugFields(debugItem).map(([label, value]) => (
                      <div key={label}>
                        <dt>{label}</dt>
                        <dd>{formatDebugValue(value)}</dd>
                      </div>
                    ))}
                  </dl>
                </details>
              </li>
            ))}
          </ul>
        </details>
      </section>
    </AppShell>
  );
}
