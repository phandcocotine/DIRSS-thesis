import { useEffect, useRef, useState } from "react";
import { useNavigate, useParams, useSearchParams } from "react-router-dom";

import {
  createSession,
  getCaseById,
  getCaseSessions,
  startTranscriptionWarmup,
} from "../api/client.js";
import { clearCurrentUser, isStaff } from "../auth/currentUser.js";
import AppShell from "../components/layout/AppShell.jsx";

const AUDIO_PROCESSOR_BUFFER_SIZE = 2048;
const MIC_INPUT_DETECTED_THRESHOLD = 0.012;
const AUDIO_PRE_ROLL_SECONDS = 1.0;
const AUDIO_START_MULTIPLIER = 3.0;
const AUDIO_END_MULTIPLIER = 1.6;
const AUDIO_MIN_ABS_START_RMS = 0.012;
const AUDIO_MIN_SPEECH_SECONDS = 0.45;
const AUDIO_END_SILENCE_SECONDS = 0.7;
const SELECTED_CAMERA_STORAGE_KEY = "live_interview_camera_id";
const AUDIO_MODE_STORAGE_KEY = "live_interview_audio_mode";
const SELECTED_INVESTIGATOR_MICROPHONE_STORAGE_KEY =
  "live_interview_investigator_microphone_id";
const SELECTED_INTERVIEWEE_MICROPHONE_STORAGE_KEY =
  "live_interview_interviewee_microphone_id";
const LEGACY_SELECTED_MICROPHONE_STORAGE_KEY = "live_interview_microphone_id";
const SPEAKER_ENROLLMENT_STORAGE_PREFIX = "live_interview_speaker_profiles";
const SPEAKER_SAMPLE_SECONDS = 5;
const SPEAKER_SAMPLE_PHRASE = "The blue bird flies high over the quiet river.";
const SPEAKER_SAMPLE_INSTRUCTION = `Say: "${SPEAKER_SAMPLE_PHRASE}"`;

function getSpeakerEnrollmentStorageKey({ caseId, sessionId }) {
  if (sessionId) {
    return `${SPEAKER_ENROLLMENT_STORAGE_PREFIX}:session:${sessionId}`;
  }
  return `${SPEAKER_ENROLLMENT_STORAGE_PREFIX}:pending:${caseId}`;
}

function loadSpeakerProfiles(storageKey) {
  try {
    return JSON.parse(window.sessionStorage.getItem(storageKey) ?? "{}");
  } catch {
    return {};
  }
}

export default function InterviewSetupPage() {
  const { caseId } = useParams();
  const [searchParams] = useSearchParams();
  const navigate = useNavigate();
  const existingSessionId = searchParams.get("sessionId") ?? "";
  const speakerProfileStorageKey = getSpeakerEnrollmentStorageKey({
    caseId,
    sessionId: existingSessionId,
  });
  const [caseRecord, setCaseRecord] = useState(null);
  const [sessions, setSessions] = useState([]);
  const [videoDevices, setVideoDevices] = useState([]);
  const [audioDevices, setAudioDevices] = useState([]);
  const [selectedCameraId, setSelectedCameraId] = useState(
    () => window.localStorage.getItem(SELECTED_CAMERA_STORAGE_KEY) ?? "",
  );
  const [audioMode, setAudioMode] = useState(
    () => window.localStorage.getItem(AUDIO_MODE_STORAGE_KEY) ?? "single",
  );
  const [selectedInvestigatorMicrophoneId, setSelectedInvestigatorMicrophoneId] = useState(
    () =>
      window.localStorage.getItem(SELECTED_INVESTIGATOR_MICROPHONE_STORAGE_KEY) ??
      window.localStorage.getItem(LEGACY_SELECTED_MICROPHONE_STORAGE_KEY) ??
      "",
  );
  const [selectedIntervieweeMicrophoneId, setSelectedIntervieweeMicrophoneId] = useState(
    () => window.localStorage.getItem(SELECTED_INTERVIEWEE_MICROPHONE_STORAGE_KEY) ?? "",
  );
  const [isLoading, setIsLoading] = useState(true);
  const [isPreviewStarting, setIsPreviewStarting] = useState(false);
  const [isCreatingSession, setIsCreatingSession] = useState(false);
  const [errorMessage, setErrorMessage] = useState("");
  const [deviceError, setDeviceError] = useState("");
  const [sessionError, setSessionError] = useState("");
  const [consentConfirmed, setConsentConfirmed] = useState(false);
  const [createdSessionId, setCreatedSessionId] = useState("");
  const [cameraPermissionGranted, setCameraPermissionGranted] = useState(false);
  const [microphonePermissionGranted, setMicrophonePermissionGranted] = useState({
    investigator: false,
    interviewee: false,
  });
  const [cameraPreviewActive, setCameraPreviewActive] = useState(false);
  const [microphoneHealth, setMicrophoneHealth] = useState({
    investigator: { status: "microphone inactive", inputDetected: false, rms: 0 },
    interviewee: { status: "microphone inactive", inputDetected: false, rms: 0 },
  });
  const [speakerProfiles, setSpeakerProfiles] = useState(() =>
    loadSpeakerProfiles(speakerProfileStorageKey),
  );
  const [speakerRecordingRole, setSpeakerRecordingRole] = useState("");
  const [speakerEnrollmentStatus, setSpeakerEnrollmentStatus] = useState("");
  const videoRef = useRef(null);
  const mediaStreamRef = useRef(null);
  const intervieweeAudioStreamRef = useRef(null);
  const microphoneTestsRef = useRef({});
  const selectedCameraIdRef = useRef("");
  const selectedInvestigatorMicrophoneIdRef = useRef("");
  const selectedIntervieweeMicrophoneIdRef = useRef("");

  useEffect(() => {
    selectedCameraIdRef.current = selectedCameraId;
  }, [selectedCameraId]);

  useEffect(() => {
    selectedInvestigatorMicrophoneIdRef.current = selectedInvestigatorMicrophoneId;
  }, [selectedInvestigatorMicrophoneId]);

  useEffect(() => {
    selectedIntervieweeMicrophoneIdRef.current = selectedIntervieweeMicrophoneId;
  }, [selectedIntervieweeMicrophoneId]);

  useEffect(() => {
    setSpeakerProfiles(loadSpeakerProfiles(speakerProfileStorageKey));
  }, [speakerProfileStorageKey]);

  useEffect(() => {
    loadSetupData();
    loadDevices();
    return () => {
      stopPreview();
    };
  }, [caseId]);

  function loadSetupData() {
    setIsLoading(true);
    Promise.all([getCaseById(caseId), getCaseSessions(caseId)])
      .then(([caseResponse, sessionResponse]) => {
        setCaseRecord(caseResponse);
        setSessions(sessionResponse);
        setErrorMessage("");
      })
      .catch((error) => {
        setErrorMessage(error.message);
      })
      .finally(() => {
        setIsLoading(false);
      });
  }

  function loadDevices() {
    if (!navigator.mediaDevices?.enumerateDevices) {
      setDeviceError("Could not access media device list");
      return Promise.resolve();
    }

    return navigator.mediaDevices
      .enumerateDevices()
      .then((devices) => {
        const cameras = devices.filter((device) => device.kind === "videoinput");
        const microphones = devices.filter((device) => device.kind === "audioinput");
        setVideoDevices(cameras);
        setAudioDevices(microphones);
        if (!selectedCameraIdRef.current && cameras[0]) {
          setSelectedCameraId(cameras[0].deviceId);
          window.localStorage.setItem(SELECTED_CAMERA_STORAGE_KEY, cameras[0].deviceId);
        }
        if (!selectedInvestigatorMicrophoneIdRef.current && microphones[0]) {
          setSelectedInvestigatorMicrophoneId(microphones[0].deviceId);
          window.localStorage.setItem(
            SELECTED_INVESTIGATOR_MICROPHONE_STORAGE_KEY,
            microphones[0].deviceId,
          );
        }
        if (!selectedIntervieweeMicrophoneIdRef.current && microphones[1]) {
          setSelectedIntervieweeMicrophoneId(microphones[1].deviceId);
          window.localStorage.setItem(
            SELECTED_INTERVIEWEE_MICROPHONE_STORAGE_KEY,
            microphones[1].deviceId,
          );
        }
        if (cameras.length === 0) {
          setDeviceError("No camera devices found");
        } else if (microphones.length === 0) {
          setDeviceError("No microphone devices found");
        } else {
          setDeviceError("");
        }
      })
      .catch((error) => {
        setDeviceError(error.message);
      });
  }

  function startPreview() {
    if (!navigator.mediaDevices?.getUserMedia) {
      setDeviceError("Could not access camera or microphone");
      return;
    }

    setIsPreviewStarting(true);
    setDeviceError("");
    stopPreview();

    startPreviewWithDeviceIds(
      selectedCameraId,
      selectedInvestigatorMicrophoneId,
      selectedIntervieweeMicrophoneId,
    ).finally(() => {
      setIsPreviewStarting(false);
    });
  }

  function buildAudioConstraint(deviceId) {
    return {
      echoCancellation: false,
      noiseSuppression: false,
      autoGainControl: true,
      ...(deviceId ? { deviceId: { exact: deviceId } } : {}),
    };
  }

  function startPreviewWithDeviceIds(
    cameraId,
    investigatorMicrophoneId,
    intervieweeMicrophoneId,
    mode = audioMode,
  ) {
    if (!navigator.mediaDevices?.getUserMedia) {
      setDeviceError("Could not access camera or microphone");
      return Promise.resolve();
    }
    if (
      mode === "dual" &&
      (!investigatorMicrophoneId ||
        !intervieweeMicrophoneId ||
        investigatorMicrophoneId === intervieweeMicrophoneId)
    ) {
      setDeviceError("Choose two different microphones for dual microphone mode.");
      return Promise.resolve();
    }

    setIsPreviewStarting(true);
    setDeviceError("");
    stopPreview();

    const primaryRequest = navigator.mediaDevices.getUserMedia({
      video: cameraId ? { deviceId: { exact: cameraId } } : true,
      audio: buildAudioConstraint(investigatorMicrophoneId),
    });
    const intervieweeRequest =
      mode === "dual"
        ? navigator.mediaDevices.getUserMedia({
            audio: buildAudioConstraint(intervieweeMicrophoneId),
            video: false,
          })
        : Promise.resolve(null);

    return Promise.all([primaryRequest, intervieweeRequest])
      .then(([stream, intervieweeStream]) => {
        mediaStreamRef.current = stream;
        intervieweeAudioStreamRef.current = intervieweeStream;
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
        }
        setCameraPermissionGranted(stream.getVideoTracks().length > 0);
        setMicrophonePermissionGranted({
          investigator: stream.getAudioTracks().length > 0,
          interviewee:
            mode !== "dual" || Boolean(intervieweeStream?.getAudioTracks().length),
        });
        setCameraPreviewActive(stream.getVideoTracks().some((track) => track.readyState === "live"));
        startMicrophoneTests({ investigator: stream, interviewee: intervieweeStream ?? stream });
        return loadDevices();
      })
      .catch((error) => {
        const message = error.message || "Could not access camera or microphone";
        setDeviceError(message);
        setCameraPermissionGranted(false);
        setMicrophonePermissionGranted({ investigator: false, interviewee: false });
        setCameraPreviewActive(false);
        setMicrophoneHealth({
          investigator: { status: "microphone inactive", inputDetected: false, rms: 0 },
          interviewee: { status: "microphone inactive", inputDetected: false, rms: 0 },
        });
      })
      .finally(() => {
        setIsPreviewStarting(false);
      });
  }

  function stopPreview() {
    stopMicrophoneTests();
    if (mediaStreamRef.current) {
      mediaStreamRef.current.getTracks().forEach((track) => {
        track.stop();
      });
    }
    mediaStreamRef.current = null;
    if (intervieweeAudioStreamRef.current) {
      intervieweeAudioStreamRef.current.getTracks().forEach((track) => track.stop());
    }
    intervieweeAudioStreamRef.current = null;
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    setCameraPreviewActive(false);
    setMicrophonePermissionGranted({ investigator: false, interviewee: false });
    setMicrophoneHealth({
      investigator: { status: "microphone inactive", inputDetected: false, rms: 0 },
      interviewee: { status: "microphone inactive", inputDetected: false, rms: 0 },
    });
  }

  function restartPreviewForDeviceChange(
    nextCameraId,
    nextInvestigatorMicrophoneId,
    nextIntervieweeMicrophoneId,
    nextMode = audioMode,
  ) {
    const previewWasActive = Boolean(mediaStreamRef.current);
    if (!previewWasActive) {
      return;
    }
    window.setTimeout(() => {
      startPreviewWithDeviceIds(
        nextCameraId,
        nextInvestigatorMicrophoneId,
        nextIntervieweeMicrophoneId,
        nextMode,
      );
    }, 0);
  }

  function startMicrophoneTests(streams) {
    stopMicrophoneTests();
    Object.entries(streams).forEach(([role, stream]) => {
      if (!stream?.getAudioTracks().length) {
        return;
      }

    try {
      const AudioContextClass = window.AudioContext || window.webkitAudioContext;
      if (!AudioContextClass) {
        setDeviceError("Could not access microphone test");
        return;
      }
      const audioContext = new AudioContextClass();
      const source = audioContext.createMediaStreamSource(stream);
      const processor = audioContext.createScriptProcessor(
        AUDIO_PROCESSOR_BUFFER_SIZE,
        1,
        1,
      );

      processor.onaudioprocess = (event) => {
        const input = event.inputBuffer.getChannelData(0);
        const output = event.outputBuffer.getChannelData(0);
        output.fill(0);
        const rms = calculateRms(input);
        setMicrophoneHealth((currentHealth) => ({
          ...currentHealth,
          [role]: {
            rms: Number(rms.toFixed(5)),
            inputDetected: currentHealth[role].inputDetected || rms >= MIC_INPUT_DETECTED_THRESHOLD,
            status: rms >= MIC_INPUT_DETECTED_THRESHOLD ? "input detected" : "microphone active",
          },
        }));
      };

      source.connect(processor);
      processor.connect(audioContext.destination);
      microphoneTestsRef.current[role] = { audioContext, source, processor };
    } catch (error) {
      setDeviceError(error.message || "Could not access microphone");
      setMicrophoneHealth((currentHealth) => ({
        ...currentHealth,
        [role]: { ...currentHealth[role], status: "microphone inactive" },
      }));
    }
    });
  }

  function stopMicrophoneTests() {
    Object.values(microphoneTestsRef.current).forEach(({ processor, source, audioContext }) => {
      processor?.disconnect();
      source?.disconnect();
      audioContext?.close();
    });
    microphoneTestsRef.current = {};
  }

  function calculateRms(samples) {
    if (!samples.length) {
      return 0;
    }
    let sum = 0;
    for (let index = 0; index < samples.length; index += 1) {
      sum += samples[index] * samples[index];
    }
    return Math.sqrt(sum / samples.length);
  }

  function average(values) {
    if (values.length === 0) {
      return 0;
    }
    return values.reduce((sum, value) => sum + value, 0) / values.length;
  }

  function recordSpeakerSample(role) {
    const activeStream =
      role === "interviewee" && audioMode === "dual"
        ? intervieweeAudioStreamRef.current
        : mediaStreamRef.current;
    const audioTrack = activeStream?.getAudioTracks()?.[0];
    if (!audioTrack || audioTrack.readyState !== "live") {
      setSpeakerEnrollmentStatus(
        `Start preview first so the ${formatSpeakerRole(role).toLowerCase()} microphone can be used.`,
      );
      return;
    }
    if (speakerRecordingRole) {
      return;
    }

    const AudioContextClass = window.AudioContext || window.webkitAudioContext;
    if (!AudioContextClass) {
      setSpeakerEnrollmentStatus("Voice sample capture is not available in this browser.");
      return;
    }

    setSpeakerRecordingRole(role);
    setSpeakerEnrollmentStatus(`${formatSpeakerRole(role)} sample waiting for speech...`);

    const sampleStream = new MediaStream([audioTrack]);
    const audioContext = new AudioContextClass();
    const source = audioContext.createMediaStreamSource(sampleStream);
    const processor = audioContext.createScriptProcessor(
      AUDIO_PROCESSOR_BUFFER_SIZE,
      1,
      1,
    );
    let isFinished = false;
    const vadState = createSpeakerSampleVadState(audioContext.sampleRate);

    const finishRecording = (capturedAudio, failureMessage = "") => {
      if (isFinished) {
        return;
      }
      isFinished = true;
      processor.disconnect();
      source.disconnect();
      audioContext.close();

      if (failureMessage) {
        setSpeakerEnrollmentStatus(failureMessage);
        setSpeakerRecordingRole("");
        return;
      }

      const wavBlob = encodeWavBlob(capturedAudio, audioContext.sampleRate);
      blobToBase64(wavBlob)
        .then((audioBlobBase64) => {
          const nextProfiles = {
            ...speakerProfiles,
            [role]: {
              audio_blob_base64: audioBlobBase64,
              recorded_at: new Date().toISOString(),
              phrase: SPEAKER_SAMPLE_PHRASE,
              capture_mode: "vad_completed_speech_segment",
            },
          };
          setSpeakerProfiles(nextProfiles);
          window.sessionStorage.setItem(
            speakerProfileStorageKey,
            JSON.stringify(nextProfiles),
          );
          setSpeakerEnrollmentStatus(`${formatSpeakerRole(role)} sample saved.`);
        })
        .catch((error) => {
          setSpeakerEnrollmentStatus(`Voice sample save failed: ${error.message}`);
        })
        .finally(() => {
          setSpeakerRecordingRole("");
        });
    };

    processor.onaudioprocess = (event) => {
      const input = event.inputBuffer.getChannelData(0);
      const output = event.outputBuffer.getChannelData(0);
      output.fill(0);
      const chunk = new Float32Array(input);
      const currentRms = calculateRms(chunk);
      vadState.rmsHistory = [...vadState.rmsHistory, currentRms].slice(-10);
      const smoothedRms = average(vadState.rmsHistory);

      if (!vadState.isSpeaking) {
        appendSpeakerPreRollChunk(vadState, chunk);
        if (
          vadState.noiseRmsValues.length <
          Math.ceil(1.0 / vadState.chunkSeconds)
        ) {
          vadState.noiseRmsValues.push(currentRms);
        }
        updateSpeakerVadThresholds(vadState);
        if (smoothedRms >= vadState.startThreshold) {
          vadState.isSpeaking = true;
          vadState.speechChunks = [...vadState.preRollChunks, chunk];
          vadState.speechSampleCount = vadState.preRollSampleCount + chunk.length;
          vadState.silenceSeconds = 0;
          setSpeakerEnrollmentStatus(
            `${formatSpeakerRole(role)} sample recording phrase...`,
          );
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

      if (
        vadState.silenceSeconds >= AUDIO_END_SILENCE_SECONDS ||
        segmentDuration >= SPEAKER_SAMPLE_SECONDS
      ) {
        const speechAudio = concatenateFloat32Chunks(vadState.speechChunks);
        if (segmentDuration < AUDIO_MIN_SPEECH_SECONDS) {
          finishRecording(
            null,
            `${formatSpeakerRole(role)} sample was too short. Please try again.`,
          );
          return;
        }
        finishRecording(speechAudio);
      }
    };

    source.connect(processor);
    processor.connect(audioContext.destination);
  }

  function createSpeakerSampleVadState(sampleRate) {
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

  function updateSpeakerVadThresholds(vadState) {
    const quietRmsValues = [...vadState.noiseRmsValues].sort((a, b) => a - b);
    if (quietRmsValues.length > 0) {
      const midpoint = Math.floor(quietRmsValues.length / 2);
      vadState.noiseFloor = quietRmsValues[midpoint];
    }
    vadState.startThreshold = Math.max(
      vadState.noiseFloor * AUDIO_START_MULTIPLIER,
      AUDIO_MIN_ABS_START_RMS,
    );
    vadState.endThreshold = Math.max(
      vadState.noiseFloor * AUDIO_END_MULTIPLIER,
      vadState.noiseFloor + 0.002,
    );
  }

  function appendSpeakerPreRollChunk(vadState, chunk) {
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

  function formatSpeakerRole(role) {
    return role === "investigator" ? "Investigator" : "Interviewee";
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

  function handleCameraChange(event) {
    const nextCameraId = event.target.value;
    setSelectedCameraId(nextCameraId);
    window.localStorage.setItem(SELECTED_CAMERA_STORAGE_KEY, nextCameraId);
    restartPreviewForDeviceChange(
      nextCameraId,
      selectedInvestigatorMicrophoneId,
      selectedIntervieweeMicrophoneId,
    );
  }

  function handleInvestigatorMicrophoneChange(event) {
    const nextMicrophoneId = event.target.value;
    setSelectedInvestigatorMicrophoneId(nextMicrophoneId);
    window.localStorage.setItem(
      SELECTED_INVESTIGATOR_MICROPHONE_STORAGE_KEY,
      nextMicrophoneId,
    );
    restartPreviewForDeviceChange(
      selectedCameraId,
      nextMicrophoneId,
      selectedIntervieweeMicrophoneId,
    );
  }

  function handleIntervieweeMicrophoneChange(event) {
    const nextMicrophoneId = event.target.value;
    setSelectedIntervieweeMicrophoneId(nextMicrophoneId);
    window.localStorage.setItem(
      SELECTED_INTERVIEWEE_MICROPHONE_STORAGE_KEY,
      nextMicrophoneId,
    );
    restartPreviewForDeviceChange(
      selectedCameraId,
      selectedInvestigatorMicrophoneId,
      nextMicrophoneId,
    );
  }

  function handleAudioModeChange(event) {
    const nextMode = event.target.value;
    setAudioMode(nextMode);
    window.localStorage.setItem(AUDIO_MODE_STORAGE_KEY, nextMode);
    restartPreviewForDeviceChange(
      selectedCameraId,
      selectedInvestigatorMicrophoneId,
      selectedIntervieweeMicrophoneId,
      nextMode,
    );
  }

  async function handleStartInterviewSession() {
    if (!consentConfirmed) {
      setSessionError("Confirm recording consent before continuing.");
      return;
    }
    setIsCreatingSession(true);
    setSessionError("");
    window.localStorage.setItem(SELECTED_CAMERA_STORAGE_KEY, selectedCameraId);
    window.localStorage.setItem(AUDIO_MODE_STORAGE_KEY, audioMode);
    window.localStorage.setItem(
      SELECTED_INVESTIGATOR_MICROPHONE_STORAGE_KEY,
      selectedInvestigatorMicrophoneId,
    );
    window.localStorage.setItem(
      SELECTED_INTERVIEWEE_MICROPHONE_STORAGE_KEY,
      selectedIntervieweeMicrophoneId,
    );

    let sessionId = existingSessionId || createdSessionId;
    try {
      if (!sessionId) {
        const createdSession = await createSession(caseId, {
          session_title: "Live Interview Session",
          status: "planned",
        });
        sessionId = createdSession.session_id;
        setCreatedSessionId(sessionId);
      }
      window.sessionStorage.setItem(
        getSpeakerEnrollmentStorageKey({ caseId, sessionId }),
        JSON.stringify(speakerProfiles),
      );
      window.sessionStorage.setItem(`recording-consent:${sessionId}`, "confirmed");
      window.sessionStorage.removeItem(getSpeakerEnrollmentStorageKey({ caseId, sessionId: "" }));
      startTranscriptionWarmup().catch(() => {});
      navigate(`/interview/live/${encodeURIComponent(sessionId)}`);
    } catch (error) {
      if (error.status === 401) {
        clearCurrentUser();
        const setupPath = `/interview/setup/${encodeURIComponent(caseId)}`;
        const returnTo = sessionId ? `${setupPath}?sessionId=${encodeURIComponent(sessionId)}` : setupPath;
        navigate("/login", { replace: true, state: { returnTo } });
      } else {
        setSessionError(error.message || "Could not prepare the interview");
      }
    } finally {
      setIsCreatingSession(false);
    }
  }

  const readinessChecks = [
    ["Consent confirmed", consentConfirmed],
    ["Camera permission granted", cameraPermissionGranted],
    ["Camera preview active", cameraPreviewActive],
    ["Investigator microphone ready", microphonePermissionGranted.investigator],
    ["Investigator microphone input detected", microphoneHealth.investigator.inputDetected],
    [
      "Interviewee microphone ready",
      audioMode !== "dual" || microphonePermissionGranted.interviewee,
    ],
    [
      "Interviewee microphone input detected",
      audioMode !== "dual" || microphoneHealth.interviewee.inputDetected,
    ],
    ["Investigator voice sample saved", Boolean(speakerProfiles.investigator)],
    ["Interviewee voice sample saved", Boolean(speakerProfiles.interviewee)],
    [
      existingSessionId
        ? "Backend session ready"
        : "Backend session ready / session can be created",
      Boolean(caseRecord?.case_id),
    ],
  ];
  const setupReady = readinessChecks.every(([, isReady]) => isReady);
  const selectedSession = sessions.find(
    (session) => session.session_id === existingSessionId,
  );
  const selectedCameraLabel =
    videoDevices.find((device) => device.deviceId === selectedCameraId)?.label ||
    (selectedCameraId ? "Selected camera" : "No camera selected");
  const getMicrophoneLabel = (deviceId, fallback) =>
    audioDevices.find((device) => device.deviceId === deviceId)?.label ||
    (deviceId ? fallback : "No microphone selected");
  const selectedInvestigatorMicrophoneLabel = getMicrophoneLabel(
    selectedInvestigatorMicrophoneId,
    "Selected investigator microphone",
  );
  const selectedIntervieweeMicrophoneLabel = getMicrophoneLabel(
    selectedIntervieweeMicrophoneId,
    "Selected interviewee microphone",
  );
  const setupFlowItems = [
    ["Preview", cameraPreviewActive && microphonePermissionGranted.investigator],
    ["Voice samples", Boolean(speakerProfiles.investigator && speakerProfiles.interviewee)],
    ["Consent", consentConfirmed],
    ["Start", setupReady],
  ];

  if (isStaff()) {
    return (
      <AppShell>
        <h1 className="page-title">INTERVIEW SETUP</h1>
        <p>This section is available to super administrators only.</p>
      </AppShell>
    );
  }

  return (
    <AppShell>
      <h1 className="page-title">INTERVIEW SETUP</h1>
      {isLoading && <p>Loading case...</p>}
      {errorMessage && <p role="alert">Could not load case: {errorMessage}</p>}
      {deviceError && <p role="alert">{deviceError}</p>}
      {sessionError && <p role="alert">{sessionError}</p>}
      <p>Selected case: {caseRecord?.case_id ?? "Unknown case"}</p>
      {existingSessionId && (
        <p>
          Selected session:{" "}
          {selectedSession?.session_title ?? existingSessionId}
        </p>
      )}

      <div className="setup-grid setup-grid-professional">
        <section className="figma-card setup-preview-card">
          <div className="setup-card-heading">
            <h2>CAMERA PREVIEW</h2>
            <span className={cameraPreviewActive ? "status-dot ready" : "status-dot not-ready"} />
          </div>
          <div className="setup-video-shell">
            <video ref={videoRef} autoPlay muted playsInline />
          </div>
          <div className="setup-action-row">
            <button
              className="figma-button"
              type="button"
              disabled={isPreviewStarting}
              onClick={startPreview}
            >
              {isPreviewStarting ? "STARTING..." : "START PREVIEW"}
            </button>
            <button
              className="figma-button secondary"
              type="button"
              disabled={!mediaStreamRef.current}
              onClick={stopPreview}
            >
              STOP PREVIEW
            </button>
          </div>
          <div className="setup-preview-overview">
            <div className="setup-overview-card setup-overview-wide">
              <span>Session context</span>
              <strong>{caseRecord?.case_id ?? "Unknown case"}</strong>
              <small>
                {selectedSession?.session_title ??
                  existingSessionId ??
                  "New live interview session"}
              </small>
            </div>
            <div className="setup-overview-card">
              <span>Camera</span>
              <strong>{selectedCameraLabel}</strong>
            </div>
            <div className="setup-overview-card">
              <span>Investigator microphone</span>
              <strong>{selectedInvestigatorMicrophoneLabel}</strong>
            </div>
            <div className="setup-overview-card">
              <span>Interviewee microphone</span>
              <strong>
                {audioMode === "dual"
                  ? selectedIntervieweeMicrophoneLabel
                  : "Shared microphone mode"}
              </strong>
            </div>
            <div className="setup-overview-card setup-overview-wide">
              <span>Speaker phrase</span>
              <strong>{SPEAKER_SAMPLE_INSTRUCTION}</strong>
              <small>Use the same phrase for both investigator and interviewee samples.</small>
            </div>
          </div>
          <ol className="setup-flow-strip" aria-label="Interview setup flow">
            {setupFlowItems.map(([label, isReady]) => (
              <li className={isReady ? "is-ready" : ""} key={label}>
                <span />
                {label}
              </li>
            ))}
          </ol>
        </section>

        <section className="figma-card setup-controls-card">
          <h2>DEVICE SETUP</h2>
          <div className="setup-control-stack">
            <label>
              Camera
              <select value={selectedCameraId} onChange={handleCameraChange}>
                {videoDevices.length === 0 && (
                  <option value="">No camera devices found</option>
                )}
                {videoDevices.map((device, index) => (
                  <option key={device.deviceId || `camera-${index}`} value={device.deviceId}>
                    {device.label || `Camera ${index + 1}`}
                  </option>
                ))}
              </select>
            </label>
            <label>
              Audio setup
              <select value={audioMode} onChange={handleAudioModeChange}>
                <option value="dual">Two separate microphones (recommended)</option>
                <option value="single">One shared microphone</option>
              </select>
              <small>
                Use two different microphones when people may speak at the same time. Each
                microphone is checked separately. Place each microphone close to its assigned
                speaker to reduce room pickup from the other person.
              </small>
            </label>
            <label>
              Investigator microphone
              <select
                value={selectedInvestigatorMicrophoneId}
                onChange={handleInvestigatorMicrophoneChange}
              >
                {audioDevices.length === 0 && (
                  <option value="">No microphone devices found</option>
                )}
                {audioDevices.map((device, index) => (
                  <option key={device.deviceId || `microphone-${index}`} value={device.deviceId}>
                    {device.label || `Microphone ${index + 1}`}
                  </option>
                ))}
              </select>
            </label>
            {audioMode === "dual" && (
              <label>
                Interviewee microphone
                <select
                  value={selectedIntervieweeMicrophoneId}
                  onChange={handleIntervieweeMicrophoneChange}
                >
                  {audioDevices.length === 0 && (
                    <option value="">No microphone devices found</option>
                  )}
                  {audioDevices.map((device, index) => (
                    <option
                      disabled={device.deviceId === selectedInvestigatorMicrophoneId}
                      key={device.deviceId || `interviewee-microphone-${index}`}
                      value={device.deviceId}
                    >
                      {device.label || `Microphone ${index + 1}`}
                    </option>
                  ))}
                </select>
              </label>
            )}
            <div className="dual-microphone-meter-grid">
              {["investigator", "interviewee"].map((role) => {
                const isSharedFallback = audioMode !== "dual" && role === "interviewee";
                const health = microphoneHealth[role];
                return (
                  <div className="setup-meter" key={role}>
                    <span>{formatSpeakerRole(role)} input</span>
                    <strong>
                      {isSharedFallback
                        ? "Shared input"
                        : health.inputDetected
                          ? "Detected"
                          : "Waiting"}
                    </strong>
                    <div className="setup-meter-bar">
                      <span
                        style={{
                          width: `${Math.min(100, (isSharedFallback ? microphoneHealth.investigator.rms : health.rms) * 1600)}%`,
                        }}
                      />
                    </div>
                    <small>
                      Current input level: {isSharedFallback ? microphoneHealth.investigator.rms : health.rms}
                    </small>
                    <small>Status: {isSharedFallback ? "shared microphone" : health.status}</small>
                  </div>
                );
              })}
            </div>
            <div className="speaker-enrollment">
              <div>
                <h3>Speaker samples</h3>
                <p>{SPEAKER_SAMPLE_INSTRUCTION}</p>
              </div>
              <div className="speaker-enrollment-grid">
                {["investigator", "interviewee"].map((role) => (
                  <div className="speaker-enrollment-card" key={role}>
                    <span className={speakerProfiles[role] ? "status-dot ready" : "status-dot not-ready"} />
                    <strong>{formatSpeakerRole(role)}</strong>
                    <small>
                      {speakerRecordingRole === role
                        ? "recording"
                        : speakerProfiles[role]
                          ? "sample ready"
                          : "not recorded"}
                    </small>
                    <button
                      className="figma-button secondary"
                      type="button"
                      disabled={
                        !(role === "interviewee" && audioMode === "dual"
                          ? intervieweeAudioStreamRef.current
                          : mediaStreamRef.current) ||
                        !microphonePermissionGranted[role] ||
                        Boolean(speakerRecordingRole)
                      }
                      onClick={() => recordSpeakerSample(role)}
                    >
                      {speakerRecordingRole === role ? "RECORDING..." : "RECORD SAMPLE"}
                    </button>
                  </div>
                ))}
              </div>
              {speakerEnrollmentStatus && <small>{speakerEnrollmentStatus}</small>}
            </div>
          </div>
        </section>

        <section className="figma-card setup-readiness-card">
          <h2>READINESS</h2>
          <label className="setup-consent-row">
            <input
              type="checkbox"
              checked={consentConfirmed}
              onChange={(event) => setConsentConfirmed(event.target.checked)}
            />{" "}
            Consent confirmed
          </label>
          <ul className="setup-check-list">
            {readinessChecks.map(([label, isReady]) => (
              <li key={label}>
                <span className={isReady ? "status-dot ready" : "status-dot not-ready"} />
                {label}
              </li>
            ))}
          </ul>
          <p>Existing sessions for this case: {sessions.length}</p>
          <button
            className="figma-button setup-start-button"
            type="button"
            disabled={!setupReady || isCreatingSession}
            onClick={handleStartInterviewSession}
          >
            {isCreatingSession
              ? existingSessionId
                ? "OPENING SESSION..."
                : "CREATING SESSION..."
              : "START INTERVIEW SESSION"}
          </button>
        </section>
      </div>
    </AppShell>
  );
}
