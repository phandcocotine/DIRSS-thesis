const DEV_API_HOST = window.location.hostname === "localhost" ? "localhost" : "127.0.0.1";
const DEFAULT_API_BASE_URL =
  window.location.port === "5173" ? `http://${DEV_API_HOST}:8000` : window.location.origin;

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL ?? DEFAULT_API_BASE_URL;

function getAuthHeaders() {
  try {
    const storedUser = window.localStorage.getItem("review_support_current_user");
    if (!storedUser) {
      return {};
    }
    const currentUser = JSON.parse(storedUser);
    return {
      ...(currentUser.media_access_token
        ? { Authorization: `Bearer ${currentUser.media_access_token}` }
        : {}),
      "X-Username": currentUser.username,
      "X-User-Role": currentUser.role,
    };
  } catch {
    return {};
  }
}

async function requestJson(path, options = {}) {
  const isFormData = options.body instanceof FormData;
  const response = await fetch(`${API_BASE_URL}${path}`, {
    ...options,
    credentials: options.credentials ?? "include",
    headers: {
      Accept: "application/json",
      ...getAuthHeaders(),
      ...(options.body && !isFormData ? { "Content-Type": "application/json" } : {}),
      ...options.headers,
    },
  });

  if (!response.ok) {
    let message = `${response.status} ${response.statusText}`;
    try {
      const errorBody = await response.json();
      if (errorBody.message) {
        message = errorBody.message;
      } else if (errorBody.detail) {
        message = errorBody.detail;
      }
    } catch {
      // Keep the HTTP status message when the backend does not return JSON.
    }
    throw Object.assign(new Error(message), { status: response.status });
  }

  const responseBody = await response.json();
  if (responseBody.status === "error") {
    throw new Error(responseBody.message ?? "API request failed");
  }
  if (!Object.hasOwn(responseBody, "data")) {
    throw new Error("API response did not include a data field");
  }
  return responseBody.data;
}

async function requestBlob(path, options = {}) {
  const { accept = "application/pdf", ...fetchOptions } = options;
  const response = await fetch(`${API_BASE_URL}${path}`, {
    ...fetchOptions,
    credentials: fetchOptions.credentials ?? "include",
    headers: {
      Accept: accept,
      ...getAuthHeaders(),
      ...fetchOptions.headers,
    },
  });

  if (!response.ok) {
    let message = `${response.status} ${response.statusText}`;
    try {
      const errorBody = await response.json();
      if (errorBody.message) {
        message = errorBody.message;
      } else if (errorBody.detail) {
        message = errorBody.detail;
      }
    } catch {
      // Keep the HTTP status message when the backend does not return JSON.
    }
    throw new Error(message);
  }

  return response.blob();
}

function patchJson(path, payload) {
  return requestJson(path, {
    method: "PATCH",
    body: JSON.stringify(payload),
  });
}

function deleteJson(path) {
  return requestJson(path, {
    method: "DELETE",
  });
}

function postJson(path, payload) {
  return requestJson(path, {
    method: "POST",
    body: payload ? JSON.stringify(payload) : undefined,
  });
}

export function loginUser(credentials) {
  return postJson("/api/auth/login", credentials);
}

export function activateProtectedMediaAccess() {
  return postJson("/api/auth/media-access");
}

export function logoutUser() {
  return postJson("/api/auth/logout");
}

export function getProtectedRecordingUrl(path) {
  if (!path.startsWith("/api/sessions/")) {
    throw new Error("Invalid recording URL");
  }
  return `${API_BASE_URL}${path}`;
}

export function confirmSessionConsent(sessionId, confirmed) {
  return postJson(`/api/sessions/${encodeURIComponent(sessionId)}/consent`, { confirmed });
}

export function fetchProtectedRecording(path, signal) {
  if (!path.startsWith("/api/sessions/")) {
    return Promise.reject(new Error("Invalid recording URL"));
  }
  return requestBlob(path, { accept: "video/mp4,video/webm", signal });
}

export function startTranscriptionWarmup() {
  return postJson("/api/system/transcription/warmup");
}

export function getTranscriptionWarmupStatus() {
  return requestJson("/api/system/transcription/status");
}

export function getSessionTranscriptionStatus(sessionId) {
  return requestJson(
    `/api/sessions/${encodeURIComponent(sessionId)}/transcription/status`,
  );
}

export function resetPassword(username) {
  return postJson("/api/auth/forgot-password", { username });
}

export function changePassword(passwordData) {
  return postJson("/api/auth/change-password", passwordData);
}

export function changeUsername(usernameData) {
  return postJson("/api/auth/change-username", usernameData);
}

export function getAuditLogs() {
  return requestJson("/api/audit-logs");
}

export function getUsers() {
  return requestJson("/api/users");
}

export function createUser(userData) {
  return postJson("/api/users", userData);
}

export function updateUser(userId, userData) {
  return patchJson(`/api/users/${encodeURIComponent(userId)}`, userData);
}

export function deleteUser(userId) {
  return deleteJson(`/api/users/${encodeURIComponent(userId)}`);
}

export function getCases() {
  return requestJson("/api/cases");
}

export function getCaseById(caseId) {
  return requestJson(`/api/cases/${encodeURIComponent(caseId)}`);
}

export function getCaseSessions(caseId) {
  return requestJson(`/api/cases/${encodeURIComponent(caseId)}/sessions`);
}

export function getSessionDetail(sessionId) {
  return requestJson(`/api/sessions/${encodeURIComponent(sessionId)}`);
}

export function getSessionEvents(sessionId) {
  return requestJson(`/api/sessions/${encodeURIComponent(sessionId)}/events`);
}

export function getSessionReports(sessionId) {
  return requestJson(`/api/sessions/${encodeURIComponent(sessionId)}/reports`);
}

export function getSessionReplayWindow(sessionId, timestamp) {
  const encodedTimestamp = encodeURIComponent(String(timestamp));
  return requestJson(
    `/api/sessions/${encodeURIComponent(sessionId)}/replay?timestamp=${encodedTimestamp}`,
  );
}

export function getApiUrl(path) {
  return `${API_BASE_URL}${path}`;
}

export function updateSessionStatus(sessionId, status) {
  return patchJson(`/api/sessions/${encodeURIComponent(sessionId)}/status`, {
    status,
  });
}

export function updateCaseStatus(caseId, status) {
  return patchJson(`/api/cases/${encodeURIComponent(caseId)}/status`, {
    status,
  });
}

export function updateCaseNotes(caseId, caseNotes) {
  return patchJson(`/api/cases/${encodeURIComponent(caseId)}/notes`, {
    case_notes: caseNotes,
  });
}

export function createCase(caseData) {
  return postJson("/api/cases", caseData);
}

export function createSession(caseId, sessionData) {
  return postJson(
    `/api/cases/${encodeURIComponent(caseId)}/sessions`,
    sessionData,
  );
}

export function createQuestionMarker(sessionId, markerData) {
  return postJson(
    `/api/sessions/${encodeURIComponent(sessionId)}/question-markers`,
    markerData,
  );
}

export function createNote(sessionId, noteData) {
  return postJson(`/api/sessions/${encodeURIComponent(sessionId)}/notes`, noteData);
}

export function generateReport(sessionId) {
  return postJson(`/api/sessions/${encodeURIComponent(sessionId)}/reports/generate`);
}

export function exportSessionReport(sessionId) {
  return requestBlob(`/api/sessions/${encodeURIComponent(sessionId)}/report/export`, {
    method: "POST",
  });
}

export function exportDatabaseBackup() {
  return requestBlob("/api/system/database/export", {
    accept: "application/octet-stream",
  });
}

export function importDatabaseBackup(databaseFile) {
  const formData = new FormData();
  formData.append("database_file", databaseFile, databaseFile.name || "app.db");
  return requestJson("/api/system/database/import", {
    method: "POST",
    body: formData,
  });
}

export function exportCaseSpreadsheet() {
  return requestBlob("/api/system/cases/export.csv", {
    accept: "text/csv",
  });
}

export function generateSessionAiSummary(sessionId) {
  return postJson(`/api/sessions/${encodeURIComponent(sessionId)}/ai-summary`);
}

export function getSessionAiSummary(sessionId) {
  return requestJson(`/api/sessions/${encodeURIComponent(sessionId)}/ai-summary`);
}

export function archiveSession(sessionId, archived) {
  return patchJson(`/api/sessions/${encodeURIComponent(sessionId)}/archive`, { archived });
}

export function uploadSessionRecording(sessionId, recordingBlob) {
  const formData = new FormData();
  formData.append("recording", recordingBlob, `${sessionId}-recording.webm`);
  return requestJson(`/api/sessions/${encodeURIComponent(sessionId)}/recording`, {
    method: "POST",
    body: formData,
  });
}

export function importSessionEvents(sessionId) {
  return postJson(`/api/sessions/${encodeURIComponent(sessionId)}/events/import`);
}

export function analyzeLiveWindow(sessionId, payload) {
  return postJson(
    `/api/sessions/${encodeURIComponent(sessionId)}/live/analyze-window`,
    payload,
  );
}
