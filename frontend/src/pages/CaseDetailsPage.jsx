import { useEffect, useRef, useState } from "react";
import { Link, useParams } from "react-router-dom";

import {
  archiveSession,
  createSession,
  getCaseById,
  getCaseSessions,
  updateCaseNotes,
  updateCaseStatus,
} from "../api/client.js";
import { getCurrentUser, isStaff, isSuperAdmin } from "../auth/currentUser.js";
import AppShell from "../components/layout/AppShell.jsx";

export default function CaseDetailsPage() {
  const { caseId } = useParams();
  const [caseRecord, setCaseRecord] = useState(null);
  const [caseStatus, setCaseStatus] = useState("active");
  const [sessions, setSessions] = useState([]);
  const [showArchivedSessions, setShowArchivedSessions] = useState(false);
  const [updatingArchiveId, setUpdatingArchiveId] = useState("");
  const [isLoading, setIsLoading] = useState(true);
  const [errorMessage, setErrorMessage] = useState("");
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [isUpdatingCaseStatus, setIsUpdatingCaseStatus] = useState(false);
  const [actionMessage, setActionMessage] = useState("");
  const [actionError, setActionError] = useState("");
  const [notesSaveStatus, setNotesSaveStatus] = useState("");
  const [pendingStatusChange, setPendingStatusChange] = useState(null);
  const notesLoadedRef = useRef(false);
  const [sessionForm, setSessionForm] = useState({
    session_title: "",
    status: "planned",
    created_by: getCurrentUser()?.username ?? "system",
  });
  const [caseNotes, setCaseNotes] = useState("");

  function loadCaseData() {
    setIsLoading(true);
    return Promise.all([getCaseById(caseId), getCaseSessions(caseId)])
      .then(([caseResponse, sessionResponse]) => {
        setCaseRecord(caseResponse);
        setCaseStatus(caseResponse.status ?? "active");
        setCaseNotes(caseResponse.case_notes ?? "");
        notesLoadedRef.current = true;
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

  useEffect(() => {
    notesLoadedRef.current = false;
    setShowArchivedSessions(false);
    loadCaseData();
  }, [caseId]);

  useEffect(() => {
    if (!notesLoadedRef.current) {
      return undefined;
    }

    window.localStorage.setItem(`case_notes_${caseId}`, caseNotes);
    setNotesSaveStatus("Saving notes...");
    const timeoutId = window.setTimeout(() => {
      updateCaseNotes(caseId, caseNotes)
        .then((updatedCase) => {
          setCaseRecord(updatedCase);
          setNotesSaveStatus("Notes saved.");
        })
        .catch((error) => {
          setNotesSaveStatus(`Could not save notes: ${error.message}`);
        });
    }, 700);

    return () => {
      window.clearTimeout(timeoutId);
    };
  }, [caseId, caseNotes]);

  function updateSessionForm(field, value) {
    setSessionForm((currentForm) => ({
      ...currentForm,
      [field]: value,
    }));
  }

  function handleCaseStatusChange(event) {
    const nextStatus = event.target.value;
    if (nextStatus === caseStatus) {
      return;
    }
    setPendingStatusChange({
      previousStatus: caseStatus,
      nextStatus,
    });
  }

  function confirmCaseStatusChange() {
    if (!pendingStatusChange) {
      return;
    }
    const { previousStatus, nextStatus } = pendingStatusChange;
    setCaseStatus(nextStatus);
    setCaseRecord((currentCase) => ({
      ...currentCase,
      status: nextStatus,
    }));
    setActionMessage("");
    setActionError("");
    setIsUpdatingCaseStatus(true);

    updateCaseStatus(caseRecord.case_id, nextStatus)
      .then((updatedCase) => {
        setCaseRecord(updatedCase);
        setCaseStatus(updatedCase.status ?? nextStatus);
        setActionMessage("Case status updated.");
      })
      .catch((error) => {
        setCaseStatus(previousStatus);
        setCaseRecord((currentCase) => ({
          ...currentCase,
          status: previousStatus,
        }));
        setActionError(error.message);
      })
      .finally(() => {
        setIsUpdatingCaseStatus(false);
        setPendingStatusChange(null);
      });
  }

  function handleCreateSession(event) {
    event.preventDefault();
    setIsSubmitting(true);
    setActionMessage("");
    setActionError("");

    createSession(caseId, sessionForm)
      .then((createdSession) => {
        setActionMessage(`Created session ${createdSession.session_id}.`);
        setSessionForm({
          session_title: "",
          status: "planned",
          created_by: getCurrentUser()?.username ?? "system",
        });
        return loadCaseData();
      })
      .catch((error) => {
        setActionError(error.message);
      })
      .finally(() => {
        setIsSubmitting(false);
      });
  }

  async function handleSessionArchive(session) {
    setActionError("");
    setActionMessage("");
    setUpdatingArchiveId(session.session_id);
    try {
      const updated = await archiveSession(session.session_id, !session.is_archived);
      setSessions((rows) => rows.map((row) => row.session_id === updated.session_id ? updated : row));
      setActionMessage(updated.is_archived ? "Session archived." : "Session restored.");
    } catch (error) {
      setActionError(error.message);
    } finally {
      setUpdatingArchiveId("");
    }
  }

  if (isLoading) {
    return (
      <AppShell>
        <h1 className="page-title">CASE DETAILS</h1>
        <p>Loading case...</p>
      </AppShell>
    );
  }

  if (errorMessage || !caseRecord) {
    return (
      <AppShell>
        <h1 className="page-title">CASE NOT FOUND</h1>
        {errorMessage && <p role="alert">Could not load case: {errorMessage}</p>}
      </AppShell>
    );
  }

  const visibleSessions = sessions.filter((session) => Boolean(session.is_archived) === showArchivedSessions);
  const canArchive = isSuperAdmin();

  return (
    <AppShell>
      <h1 className="page-title">CASE DETAILS</h1>
      <p className="case-id-pill">{caseRecord.case_id}</p>

      <section className="figma-card table-card case-overview-card">
        <div className="table-card-header center">
          <h2>CASE OVERVIEW</h2>
        </div>
        <div className="figma-table-wrap">
          <table className="figma-table">
            <thead>
              <tr>
                <th>STUDENT</th>
                <th>STUDENT ID</th>
                <th>INCIDENT</th>
                <th>STATUS</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td>{caseRecord.student_name}</td>
                <td>{caseRecord.student_id}</td>
                <td>{caseRecord.incident_title}</td>
                <td className={caseStatus === "active" ? "status-active" : "status-muted"}>
                  <select
                    aria-label="Case status"
                    className="table-status-select"
                    disabled={isUpdatingCaseStatus}
                    value={caseStatus}
                    onChange={handleCaseStatusChange}
                  >
                    <option value="active">Active</option>
                    <option value="pending">Pending review</option>
                    <option value="resolved">Resolved</option>
                    <option value="archived">Archived</option>
                  </select>
                </td>
              </tr>
            </tbody>
          </table>
        </div>
      </section>

      <section className="figma-card table-card sessions-card">
        <div className="table-card-header center">
          <h2>SESSIONS</h2>
        </div>
        <form className="session-create-form" onSubmit={handleCreateSession}>
            <div className="session-form-grid">
              <label>
                Session Title
                <input
                  required
                  value={sessionForm.session_title}
                  onChange={(event) =>
                    updateSessionForm("session_title", event.target.value)
                  }
                />
              </label>
              <label>
                Status
                <select
                  value={sessionForm.status}
                  onChange={(event) =>
                    updateSessionForm("status", event.target.value)
                  }
                >
                  <option value="planned">Planned</option>
                  <option value="completed">Complete</option>
                </select>
              </label>
              <div className="form-readonly-note" aria-label="Session creator">
                <span className="created-by-kicker">Created by</span>
                <strong>{getCurrentUser()?.username ?? "current user"}</strong>
              </div>
              <button className="figma-button" type="submit" disabled={isSubmitting}>
                {isSubmitting ? "CREATING..." : "CREATE"}
              </button>
            </div>
        </form>
        <div className="session-list-header">
          {actionMessage && <p>{actionMessage}</p>}
          {actionError && <p role="alert">Action failed: {actionError}</p>}
          <div className="session-list-toolbar">
            <h3>{showArchivedSessions ? "ARCHIVED SESSIONS" : "SESSION LIST"}</h3>
            <button className="table-action" type="button" onClick={() => setShowArchivedSessions(!showArchivedSessions)}>
              {showArchivedSessions ? "Show current sessions" : "View archived sessions"}
            </button>
          </div>
        </div>
        <div className="figma-table-wrap">
          <table className="figma-table">
            <thead>
              <tr>
                <th>TITLE</th>
                <th>STATUS</th>
                <th>START</th>
                <th>POST-SESSION REVIEW</th>
                {canArchive && <th>ARCHIVE</th>}
              </tr>
            </thead>
            <tbody>
              {visibleSessions.map((session) => {
                const canStart =
                  !isStaff() && !session.is_archived && ["planned", "active"].includes(session.status);
                const showContinue = !isStaff() && !session.is_archived && session.status === "in_progress";
                const canReview = session.status === "completed";
                const startTarget = `/interview/setup/${caseRecord.case_id}?sessionId=${encodeURIComponent(
                      session.session_id,
                    )}`;
                return (
                  <tr key={session.session_id}>
                    <td>{session.session_title}</td>
                    <td>{String(session.status).replace("_", " ").toUpperCase()}</td>
                    <td>
                      {canStart || showContinue ? (
                        <Link className="table-action" to={startTarget}>
                          {showContinue ? "CONTINUE" : "START"}
                        </Link>
                      ) : (
                        <span className="table-action is-disabled" aria-disabled="true">
                          START
                        </span>
                      )}
                    </td>
                    <td>
                      {canReview ? (
                        <Link
                          className="table-action"
                          to={`/sessions/${session.session_id}/post-session`}
                        >
                          REVIEW
                        </Link>
                      ) : (
                        <span className="table-action is-disabled" aria-disabled="true">
                          REVIEW
                        </span>
                      )}
                    </td>
                    {canArchive && (
                      <td><button className="table-action" type="button" disabled={Boolean(updatingArchiveId)}
                        onClick={() => handleSessionArchive(session)}>
                        {session.is_archived ? "Restore" : "Archive"}
                      </button></td>
                    )}
                  </tr>
                );
              })}
              {visibleSessions.length === 0 && (
                <tr>
                  <td colSpan={canArchive ? 5 : 4}>
                    {showArchivedSessions ? "This case has no archived sessions." : "This case has no current sessions."}
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </section>

      <section className="figma-card notes-card">
        <h2>NOTES</h2>
        {notesSaveStatus && <p className="notes-save-status">{notesSaveStatus}</p>}
        <textarea
          aria-label="Investigator notes"
          rows="4"
          value={caseNotes}
          onChange={(event) => setCaseNotes(event.target.value)}
        />
      </section>

      {pendingStatusChange && (
        <div className="modal-backdrop" role="presentation">
          <section className="modal-panel confirm-modal figma-modal" role="dialog" aria-modal="true">
            <h2>CONFIRM STATUS CHANGE</h2>
            <p>
              Change this case status from{" "}
              <strong>{pendingStatusChange.previousStatus}</strong> to{" "}
              <strong>{pendingStatusChange.nextStatus}</strong>?
            </p>
            <div className="modal-actions">
              <button
                className="figma-button"
                type="button"
                disabled={isUpdatingCaseStatus}
                onClick={confirmCaseStatusChange}
              >
                CONFIRM
              </button>
              <button
                className="figma-button secondary"
                type="button"
                disabled={isUpdatingCaseStatus}
                onClick={() => setPendingStatusChange(null)}
              >
                CANCEL
              </button>
            </div>
          </section>
        </div>
      )}
    </AppShell>
  );
}
