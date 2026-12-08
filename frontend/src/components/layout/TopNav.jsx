import { useState } from "react";
import { Link } from "react-router-dom";
import PasswordInput from "../PasswordInput.jsx";

import {
  changePassword,
  changeUsername,
  createCase,
  getAuditLogs,
  logoutUser,
} from "../../api/client.js";
import { figmaAssets } from "../../assets/figmaAssets.js";
import {
  clearCurrentUser,
  formatRoleLabel,
  getCurrentUser,
  setCurrentUser,
} from "../../auth/currentUser.js";
import {
  getPasswordValidationError,
  passwordRequirementText,
} from "../../auth/passwordRules.js";

const emptyCaseForm = {
  student_name: "",
  student_id: "",
  incident_title: "",
  incident_description: "",
  status: "active",
};

const emptySettingsForm = {
  username: "",
  newUsername: "",
  currentPassword: "",
  newPassword: "",
  confirmPassword: "",
};

export default function TopNav() {
  const [currentUser, setCurrentUserState] = useState(getCurrentUser());
  const [isNewCaseOpen, setIsNewCaseOpen] = useState(false);
  const [isProfileMenuOpen, setIsProfileMenuOpen] = useState(false);
  const [isProfileOpen, setIsProfileOpen] = useState(false);
  const [profileMode, setProfileMode] = useState("username");
  const [isAuditOpen, setIsAuditOpen] = useState(false);
  const [auditLogs, setAuditLogs] = useState([]);
  const [caseForm, setCaseForm] = useState(emptyCaseForm);
  const [settingsForm, setSettingsForm] = useState(emptySettingsForm);
  const [isCreatingCase, setIsCreatingCase] = useState(false);
  const [caseMessage, setCaseMessage] = useState("");
  const [caseError, setCaseError] = useState("");
  const [settingsMessage, setSettingsMessage] = useState("");
  const [settingsError, setSettingsError] = useState("");
  const [isSavingSettings, setIsSavingSettings] = useState(false);
  const [auditError, setAuditError] = useState("");

  function updateCaseForm(field, value) {
    setCaseForm((currentForm) => ({
      ...currentForm,
      [field]: value,
    }));
  }

  function updateSettingsForm(field, value) {
    setSettingsForm((currentForm) => ({
      ...currentForm,
      [field]: value,
    }));
  }

  function handleCreateCase(event) {
    event.preventDefault();
    setIsCreatingCase(true);
    setCaseMessage("");
    setCaseError("");

    createCase(caseForm)
      .then((createdCase) => {
        setCaseMessage(`Created case ${createdCase.case_id}.`);
        setCaseForm(emptyCaseForm);
        setIsNewCaseOpen(false);
        window.dispatchEvent(new CustomEvent("case-created"));
      })
      .catch((error) => {
        setCaseError(error.message);
      })
      .finally(() => {
        setIsCreatingCase(false);
      });
  }

  function handleSaveSettings(event) {
    event.preventDefault();
    setSettingsMessage("");
    setSettingsError("");

    setIsSavingSettings(true);

    if (profileMode === "username") {
      changeUsername({
        username: settingsForm.username,
        current_password: settingsForm.currentPassword,
        new_username: settingsForm.newUsername,
      })
        .then((updatedUser) => {
          const nextUser = {
            ...currentUser,
            ...updatedUser,
          };
          setCurrentUser(nextUser);
          setCurrentUserState(nextUser);
          setSettingsMessage("Username changed.");
          setSettingsForm({
            ...emptySettingsForm,
            username: nextUser.username,
            newUsername: nextUser.username,
          });
        })
        .catch((error) => {
          setSettingsError(error.message);
        })
        .finally(() => {
          setIsSavingSettings(false);
        });
      return;
    }

    if (settingsForm.newPassword !== settingsForm.confirmPassword) {
      setSettingsError("New password and confirmation do not match.");
      setIsSavingSettings(false);
      return;
    }

    const validationError = getPasswordValidationError(settingsForm.newPassword);
    if (validationError) {
      setSettingsError(validationError);
      setIsSavingSettings(false);
      return;
    }

    changePassword({
      username: settingsForm.username,
      current_password: settingsForm.currentPassword,
      new_password: settingsForm.newPassword,
    })
      .then(() => {
        const storedUser = getCurrentUser();
        if (storedUser) {
          setCurrentUser({ ...storedUser, uses_default_password: false });
          setCurrentUserState({ ...storedUser, uses_default_password: false });
        }
        setSettingsMessage("Password changed.");
        setSettingsForm({
          ...emptySettingsForm,
          username: getCurrentUser()?.username ?? "",
          newUsername: getCurrentUser()?.username ?? "",
        });
      })
      .catch((error) => {
        setSettingsError(error.message);
      })
      .finally(() => {
        setIsSavingSettings(false);
      });
  }

  function openProfile(mode) {
    const username = getCurrentUser()?.username ?? "";
    setProfileMode(mode);
    setSettingsForm({
      ...emptySettingsForm,
      username,
      newUsername: username,
    });
    setSettingsMessage("");
    setSettingsError("");
    setIsProfileMenuOpen(false);
    setIsProfileOpen(true);
  }

  function openAuditLogs() {
    setAuditError("");
    getAuditLogs()
      .then((logs) => {
        setAuditLogs(logs);
        setIsAuditOpen(true);
      })
      .catch((error) => {
        setAuditError(error.message);
      });
  }

  function handleLogout() {
    logoutUser()
      .catch(() => {})
      .finally(() => {
        clearCurrentUser();
        setCurrentUserState(null);
      });
  }

  return (
    <>
      <header className="top-nav">
        <Link className="brand-lockup" to="/dashboard" aria-label="Dashboard">
          <img src={figmaAssets.logo} alt="" className="brand-logo" />
          <span>DISCIPLINARY ACTION INVESTIGATION SUPPORT TOOL</span>
        </Link>

        <nav className="top-nav-actions" aria-label="Main navigation">
          <span className="current-role-pill">
            {currentUser?.username} - {formatRoleLabel(currentUser?.role)}
          </span>
          <button
            className="nav-expand-button nav-new-case-button"
            type="button"
            onClick={() => setIsNewCaseOpen(true)}
            aria-label="New Case"
          >
            <span className="nav-expand-icon nav-plus-icon">+</span>
            <span className="nav-expand-label">New Case</span>
          </button>
          <Link className="nav-expand-button" to="/dashboard" aria-label="Dashboard">
            <span className="nav-expand-icon">
              <img src={figmaAssets.dashboard} alt="" />
            </span>
            <span className="nav-expand-label">Dashboard</span>
          </Link>
          {currentUser?.role === "super_admin" && (
            <Link className="nav-expand-button" to="/users" aria-label="User Management">
              <span className="nav-expand-icon">
                <img src={figmaAssets.userManagement} alt="" />
              </span>
              <span className="nav-expand-label">Users</span>
            </Link>
          )}
          {currentUser?.role === "super_admin" && (
            <button
              className="nav-expand-button"
              type="button"
              aria-label="Audit Logs"
              onClick={openAuditLogs}
            >
              <span className="nav-expand-icon">
                <img src={figmaAssets.logs} alt="" />
              </span>
              <span className="nav-expand-label">Logs</span>
            </button>
          )}
          <div className="profile-menu-wrap">
            <button
              className="nav-expand-button profile-nav-button"
              type="button"
              aria-label="Profile Management"
              onClick={() => setIsProfileMenuOpen((isOpen) => !isOpen)}
            >
              <span className="nav-expand-icon">
                <img src={figmaAssets.profile} alt="" />
              </span>
              <span className="nav-expand-label">Profile</span>
            </button>
            {isProfileMenuOpen && (
              <div className="profile-menu" role="menu">
                <button type="button" onClick={() => openProfile("username")}>
                  Change username
                </button>
                <button type="button" onClick={() => openProfile("password")}>
                  Change password
                </button>
              </div>
            )}
          </div>
          <Link className="nav-expand-button" to="/login" aria-label="Logout" onClick={handleLogout}>
            <span className="nav-expand-icon">
              <img src={figmaAssets.logout} alt="" />
            </span>
            <span className="nav-expand-label">Logout</span>
          </Link>
        </nav>
      </header>
      {auditError && <p className="top-nav-alert" role="alert">{auditError}</p>}

      {isNewCaseOpen && (
        <div className="modal-backdrop" role="presentation">
          <section className="modal-panel figma-modal" role="dialog" aria-modal="true">
            <h2>NEW CASE</h2>
            <form onSubmit={handleCreateCase}>
              <div className="modal-grid">
                <label>
                  Student Name
                  <input
                    required
                    value={caseForm.student_name}
                    onChange={(event) =>
                      updateCaseForm("student_name", event.target.value)
                    }
                  />
                </label>
                <label>
                  Status
                  <select
                    value={caseForm.status}
                    onChange={(event) => updateCaseForm("status", event.target.value)}
                  >
                    <option value="active">Active</option>
                    <option value="pending">Pending review</option>
                    <option value="resolved">Resolved</option>
                    <option value="archived">Archived</option>
                  </select>
                </label>
                <label>
                  Student ID
                  <input
                    required
                    value={caseForm.student_id}
                    onChange={(event) =>
                      updateCaseForm("student_id", event.target.value)
                    }
                  />
                </label>
                <label>
                  Incident Title
                  <input
                    required
                    value={caseForm.incident_title}
                    onChange={(event) =>
                      updateCaseForm("incident_title", event.target.value)
                    }
                  />
                </label>
                <label className="modal-wide">
                  Incident Description
                  <textarea
                    rows="4"
                    value={caseForm.incident_description}
                    onChange={(event) =>
                      updateCaseForm("incident_description", event.target.value)
                    }
                  />
                </label>
              </div>
              <div className="modal-actions">
                <button className="figma-button" type="submit" disabled={isCreatingCase}>
                  {isCreatingCase ? "CREATING..." : "CREATE CASE"}
                </button>
                <button
                  className="figma-button secondary"
                  type="button"
                  onClick={() => setIsNewCaseOpen(false)}
                >
                  CANCEL
                </button>
              </div>
            </form>
            {caseMessage && <p>{caseMessage}</p>}
            {caseError && <p role="alert">Could not create case: {caseError}</p>}
          </section>
        </div>
      )}

      {isProfileOpen && (
        <div className="modal-backdrop" role="presentation">
          <section className="modal-panel figma-modal" role="dialog" aria-modal="true">
            <h2>PROFILE MANAGEMENT</h2>
            <div className="segmented-control">
              <button
                type="button"
                className={profileMode === "username" ? "active" : ""}
                onClick={() => openProfile("username")}
              >
                Change username
              </button>
              <button
                type="button"
                className={profileMode === "password" ? "active" : ""}
                onClick={() => openProfile("password")}
              >
                Change password
              </button>
            </div>
            <form onSubmit={handleSaveSettings}>
              <input type="hidden" value={settingsForm.username} readOnly />
              {profileMode === "username" && (
                <div className="form-row">
                  <label htmlFor="settings-new-username">New Username</label>
                  <input
                    id="settings-new-username"
                    required
                    value={settingsForm.newUsername}
                    onChange={(event) =>
                      updateSettingsForm("newUsername", event.target.value)
                    }
                  />
                </div>
              )}
              <div className="form-row">
                <label htmlFor="settings-current-password">Current Password</label>
                <PasswordInput
                  id="settings-current-password"
                  required
                  autoComplete="current-password"
                  value={settingsForm.currentPassword}
                  onChange={(event) =>
                    updateSettingsForm("currentPassword", event.target.value)
                  }
                />
              </div>
              {profileMode === "password" && (
                <>
                  <div className="form-row">
                    <label htmlFor="settings-new-password">New Password</label>
                    <PasswordInput
                      id="settings-new-password"
                      required
                      value={settingsForm.newPassword}
                      onChange={(event) =>
                        updateSettingsForm("newPassword", event.target.value)
                      }
                    />
                  </div>
                  <div className="form-row">
                    <label htmlFor="settings-confirm-password">Confirm New Password</label>
                    <PasswordInput
                      id="settings-confirm-password"
                      required
                      value={settingsForm.confirmPassword}
                      onChange={(event) =>
                        updateSettingsForm("confirmPassword", event.target.value)
                      }
                    />
                    <small>{passwordRequirementText}</small>
                  </div>
                </>
              )}
              <div className="modal-actions">
                <button className="figma-button" type="submit" disabled={isSavingSettings}>
                  {isSavingSettings ? "SAVING..." : "SAVE CHANGES"}
                </button>
                <button
                  className="figma-button secondary"
                  type="button"
                  onClick={() => setIsProfileOpen(false)}
                >
                  CANCEL
                </button>
              </div>
            </form>
            {settingsMessage && <p>{settingsMessage}</p>}
            {settingsError && <p role="alert">{settingsError}</p>}
          </section>
        </div>
      )}

      {isAuditOpen && (
        <div className="modal-backdrop" role="presentation">
          <section className="modal-panel figma-modal" role="dialog" aria-modal="true">
            <h2>ACTIVITY LOGS</h2>
            <div className="audit-log-list">
              {auditLogs.map((log) => (
                <article className="audit-log-item" key={log.id}>
                  <strong>{log.action.replaceAll("_", " ").toUpperCase()}</strong>
                  <span>
                    {log.username} ({formatRoleLabel(log.role)}) -{" "}
                    {new Date(log.created_at).toLocaleString()}
                  </span>
                  <p>{log.description}</p>
                </article>
              ))}
              {auditLogs.length === 0 && <p>No activity logs yet.</p>}
            </div>
            <div className="modal-actions">
              <button
                className="figma-button secondary"
                type="button"
                onClick={() => setIsAuditOpen(false)}
              >
                CLOSE
              </button>
            </div>
          </section>
        </div>
      )}
    </>
  );
}
