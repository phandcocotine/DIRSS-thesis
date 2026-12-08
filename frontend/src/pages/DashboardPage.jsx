import { useEffect, useState } from "react";

import {
  exportCaseSpreadsheet,
  exportDatabaseBackup,
  getCases,
  importDatabaseBackup,
} from "../api/client.js";
import { Link } from "react-router-dom";

import { getCurrentUser } from "../auth/currentUser.js";
import AppShell from "../components/layout/AppShell.jsx";
import CaseOverviewTable from "../components/placeholders/CaseOverviewTable.jsx";

export default function DashboardPage() {
  const [cases, setCases] = useState([]);
  const [searchQuery, setSearchQuery] = useState("");
  const [caseView, setCaseView] = useState("current");
  const [sortMode, setSortMode] = useState("newest");
  const [isLoading, setIsLoading] = useState(true);
  const [errorMessage, setErrorMessage] = useState("");
  const [dataActionMessage, setDataActionMessage] = useState("");
  const [dataActionError, setDataActionError] = useState("");
  const [isDataActionRunning, setIsDataActionRunning] = useState(false);

  function loadCases() {
    setIsLoading(true);
    return getCases()
      .then((caseRecords) => {
        setCases(caseRecords);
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
    loadCases();
    window.addEventListener("case-created", loadCases);
    return () => {
      window.removeEventListener("case-created", loadCases);
    };
  }, []);

  function getDateValue(value) {
    const timestamp = Date.parse(value ?? "");
    return Number.isFinite(timestamp) ? timestamp : 0;
  }

  const activeCases = cases.filter((caseRecord) => caseRecord.status === "active");
  const archivedCases = cases.filter((caseRecord) => caseRecord.status === "archived");
  const currentUser = getCurrentUser();
  const canManageData = currentUser?.role === "super_admin";
  const normalizedSearchQuery = searchQuery.trim().toLowerCase();
  const searchedCases = normalizedSearchQuery
    ? cases.filter((caseRecord) =>
        [
          caseRecord.case_id,
          caseRecord.student_name,
          caseRecord.student_id,
          caseRecord.incident_title,
          caseRecord.status,
        ]
          .filter(Boolean)
          .some((value) =>
            String(value).toLowerCase().includes(normalizedSearchQuery),
          ),
      )
    : cases;
  const statusFilteredCases = searchedCases.filter((caseRecord) => {
    if (caseView === "all") {
      return true;
    }
    if (caseView === "current") {
      return caseRecord.status !== "archived";
    }
    return caseRecord.status === caseView;
  });
  const visibleCases = [...statusFilteredCases].sort((firstCase, secondCase) => {
    if (sortMode === "status") {
      const firstActive = firstCase.status === "active" ? 0 : 1;
      const secondActive = secondCase.status === "active" ? 0 : 1;
      if (firstActive !== secondActive) {
        return firstActive - secondActive;
      }
      return getDateValue(secondCase.created_at) - getDateValue(firstCase.created_at);
    }
    if (sortMode === "recent_sessions") {
      const latestSessionDifference =
        getDateValue(secondCase.latest_session_date) -
        getDateValue(firstCase.latest_session_date);
      if (latestSessionDifference !== 0) {
        return latestSessionDifference;
      }
      return (secondCase.session_count ?? 0) - (firstCase.session_count ?? 0);
    }
    return getDateValue(secondCase.created_at) - getDateValue(firstCase.created_at);
  });

  function downloadBlob(blob, filename) {
    const downloadUrl = window.URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = downloadUrl;
    link.download = filename;
    document.body.appendChild(link);
    link.click();
    link.remove();
    window.URL.revokeObjectURL(downloadUrl);
  }

  function runDataAction(action) {
    setIsDataActionRunning(true);
    setDataActionMessage("");
    setDataActionError("");
    return action()
      .catch((error) => {
        setDataActionError(error.message);
      })
      .finally(() => {
        setIsDataActionRunning(false);
      });
  }

  function handleDatabaseExport() {
    runDataAction(() =>
      exportDatabaseBackup().then((backupBlob) => {
        const dateStamp = new Date().toISOString().slice(0, 10);
        downloadBlob(backupBlob, `review-support-database-backup-${dateStamp}.db`);
        setDataActionMessage("Database backup exported.");
      }),
    );
  }

  function handleDatabaseImport(event) {
    const [databaseFile] = event.target.files ?? [];
    event.target.value = "";
    if (!databaseFile) {
      return;
    }

    runDataAction(() =>
      importDatabaseBackup(databaseFile).then((response) => {
        setDataActionMessage(response.message ?? "Database import staged. Restart the desktop app to apply it.");
      }),
    );
  }

  function handleCaseSpreadsheetExport() {
    runDataAction(() =>
      exportCaseSpreadsheet().then((csvBlob) => {
        const dateStamp = new Date().toISOString().slice(0, 10);
        downloadBlob(csvBlob, `review-support-cases-${dateStamp}.csv`);
        setDataActionMessage("Case spreadsheet exported.");
      }),
    );
  }

  return (
    <AppShell>
      <header className="dashboard-intro">
        <h1 className="page-title">CASE DASHBOARD</h1>
        <p className="dashboard-help">
          Choose a case below to continue a session, review completed sessions, or update case information.
        </p>

        {isLoading && <p className="dashboard-notice">Loading cases...</p>}
        {errorMessage && (
          <p className="dashboard-notice" role="alert">
            Could not load cases: {errorMessage}
          </p>
        )}
        {currentUser?.uses_default_password && (
          <p className="dashboard-notice" role="alert">
            Default password is still in use. Change it from Profile Management before regular use.
          </p>
        )}
      </header>

      <div className="summary-grid">
        <button
          className="metric-card red"
          type="button"
          onClick={() => {
            setCaseView("all");
            setSortMode("newest");
          }}
        >
          <h2>ALL CASES</h2>
          <strong>{cases.length}</strong>
        </button>

        <button
          className="metric-card green"
          type="button"
          onClick={() => {
            setCaseView("active");
            setSortMode("status");
          }}
        >
          <h2>ACTIVE CASES</h2>
          <strong>{activeCases.length}</strong>
        </button>

        <button
          className="metric-card blue"
          type="button"
          onClick={() => {
            setCaseView("archived");
            setSortMode("newest");
          }}
        >
          <h2>ARCHIVED CASES</h2>
          <strong>{archivedCases.length}</strong>
        </button>
      </div>

      <section className="figma-card table-card">
        <div className="table-card-header">
          <h2>CASE LIST</h2>
          <div className="case-list-controls">
            <label className="search-inline">
              <span>Search</span>
              <input
                aria-label="Search cases"
                placeholder="Name, student ID, case ID, or status"
                value={searchQuery}
                onChange={(event) => setSearchQuery(event.target.value)}
              />
            </label>
            <label className="case-view-select">
              <span>Show</span>
              <select
                aria-label="Choose which cases to show"
                value={caseView}
                onChange={(event) => setCaseView(event.target.value)}
              >
                <option value="current">Current cases</option>
                <option value="archived">Archived cases</option>
                <option value="all">All cases</option>
                <option value="active">Active cases only</option>
                <option value="pending">Pending cases only</option>
                <option value="resolved">Resolved cases only</option>
              </select>
            </label>
          </div>
        </div>
        <p className="case-list-help">
          Archived cases are kept for records and can be opened at any time from the “Archived cases” view.
        </p>
        <CaseOverviewTable cases={visibleCases} LinkComponent={Link} />
      </section>

      {canManageData && (
        <section className="figma-card data-management-card">
          <div className="table-card-header">
            <h2>BACKUP AND EXPORT</h2>
          </div>
          <div className="data-management-actions">
            <button
              className="figma-button"
              type="button"
              disabled={isDataActionRunning}
              onClick={handleDatabaseExport}
            >
              BACK UP ALL SYSTEM DATA
            </button>
            <label className="figma-button file-action-button" aria-disabled={isDataActionRunning}>
              RESTORE FROM BACKUP
              <input
                accept=".db,.sqlite,.sqlite3,application/octet-stream"
                disabled={isDataActionRunning}
                type="file"
                onChange={handleDatabaseImport}
              />
            </label>
            <button
              className="figma-button"
              type="button"
              disabled={isDataActionRunning}
              onClick={handleCaseSpreadsheetExport}
            >
              DOWNLOAD CASE LIST
            </button>
          </div>
          <p className="data-management-help">
            Use a backup file to keep a copy of all local records. Restore only a backup created by this system.
          </p>
          {dataActionMessage && <p>{dataActionMessage}</p>}
          {dataActionError && <p role="alert">Could not complete data action: {dataActionError}</p>}
        </section>
      )}
    </AppShell>
  );
}
