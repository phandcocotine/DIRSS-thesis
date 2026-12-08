import { useEffect, useState } from "react";
import PasswordInput from "../components/PasswordInput.jsx";

import {
  createUser,
  deleteUser,
  getUsers,
  updateUser,
} from "../api/client.js";
import { formatRoleLabel, isSuperAdmin } from "../auth/currentUser.js";
import {
  getPasswordValidationError,
  passwordRequirementText,
} from "../auth/passwordRules.js";
import AppShell from "../components/layout/AppShell.jsx";

const emptyUserForm = {
  username: "",
  password: "",
  role: "staff",
  is_active: true,
};

export default function UserManagementPage() {
  const [users, setUsers] = useState([]);
  const [isLoading, setIsLoading] = useState(true);
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [isCreateModalOpen, setIsCreateModalOpen] = useState(false);
  const [editingUser, setEditingUser] = useState(null);
  const [createForm, setCreateForm] = useState(emptyUserForm);
  const [editForm, setEditForm] = useState(emptyUserForm);
  const [message, setMessage] = useState("");
  const [errorMessage, setErrorMessage] = useState("");
  const [archiveTargetUser, setArchiveTargetUser] = useState(null);

  function loadUsers() {
    setIsLoading(true);
    return getUsers()
      .then((userRecords) => {
        setUsers(userRecords);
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
    loadUsers();
  }, []);

  if (!isSuperAdmin()) {
    return (
      <AppShell>
        <h1 className="page-title">USER MANAGEMENT</h1>
        <p>This section is available to super administrators only.</p>
      </AppShell>
    );
  }

  function updateCreateForm(field, value) {
    setCreateForm((currentForm) => ({
      ...currentForm,
      [field]: value,
    }));
  }

  function updateEditForm(field, value) {
    setEditForm((currentForm) => ({
      ...currentForm,
      [field]: value,
    }));
  }

  function validatePasswordIfPresent(password, isRequired) {
    if (!password && !isRequired) {
      return "";
    }
    return getPasswordValidationError(password);
  }

  function handleCreateUser(event) {
    event.preventDefault();
    const validationError = validatePasswordIfPresent(createForm.password, true);
    if (validationError) {
      setErrorMessage(validationError);
      return;
    }

    setIsSubmitting(true);
    setMessage("");
    setErrorMessage("");
    createUser(createForm)
      .then((createdUser) => {
        setUsers((currentUsers) => [createdUser, ...currentUsers]);
        setMessage(`Created user ${createdUser.username}.`);
        setCreateForm(emptyUserForm);
        setIsCreateModalOpen(false);
      })
      .catch((error) => {
        setErrorMessage(error.message);
      })
      .finally(() => {
        setIsSubmitting(false);
      });
  }

  function openEditModal(user) {
    setEditingUser(user);
    setEditForm({
      username: user.username,
      password: "",
      role: user.role,
      is_active: user.is_active,
    });
    setMessage("");
    setErrorMessage("");
  }

  function handleSaveUser(event) {
    event.preventDefault();
    const validationError = validatePasswordIfPresent(editForm.password, false);
    if (validationError) {
      setErrorMessage(validationError);
      return;
    }

    setIsSubmitting(true);
    setMessage("");
    setErrorMessage("");
    updateUser(editingUser.id, {
      username: editForm.username,
      password: editForm.password || null,
      role: editForm.role,
      is_active: editForm.is_active,
    })
      .then((updatedUser) => {
        setUsers((currentUsers) =>
          currentUsers.map((user) =>
            user.id === updatedUser.id ? updatedUser : user,
          ),
        );
        setMessage(`Updated user ${updatedUser.username}.`);
        setEditingUser(null);
        setEditForm(emptyUserForm);
      })
      .catch((error) => {
        setErrorMessage(error.message);
      })
      .finally(() => {
        setIsSubmitting(false);
      });
  }

  function handleDeleteUser() {
    if (!archiveTargetUser) {
      return;
    }
    setMessage("");
    setErrorMessage("");
    deleteUser(archiveTargetUser.id)
      .then(() => {
        setUsers((currentUsers) =>
          currentUsers.map((user) =>
            user.id === archiveTargetUser.id ? { ...user, is_active: false } : user,
          ),
        );
        setMessage("User archived.");
        setArchiveTargetUser(null);
      })
      .catch((error) => {
        setErrorMessage(error.message);
      });
  }

  return (
    <AppShell>
      <h1 className="page-title">USER MANAGEMENT</h1>

      <button className="metric-card user-create-button" type="button" onClick={() => setIsCreateModalOpen(true)}>
        CREATE USER
      </button>
      {isLoading && <p>Loading users...</p>}
      {message && <p>{message}</p>}
      {errorMessage && <p role="alert">{errorMessage}</p>}

      <section className="figma-card table-card user-table-card">
        <div className="table-card-header">
          <h2>USERS</h2>
        </div>
        <div className="figma-table-wrap">
          <table className="figma-table">
            <thead>
              <tr>
                <th>USERNAME</th>
                <th>ROLE</th>
                <th>STATUS</th>
                <th>ACTION</th>
              </tr>
            </thead>
            <tbody>
              {users.map((user) => (
                <tr key={user.id}>
                  <td>{user.username}</td>
                  <td>{formatRoleLabel(user.role)}</td>
                  <td className={user.is_active ? "status-active" : "status-muted"}>
                    {user.is_active ? "ACTIVE" : "INACTIVE"}
                  </td>
                  <td>
                    <button className="table-action" type="button" onClick={() => openEditModal(user)}>
                      EDIT
                    </button>{" "}
                    <button
                      className="danger-button"
                      type="button"
                      onClick={() => setArchiveTargetUser(user)}
                    >
                      ARCHIVE
                    </button>
                  </td>
                </tr>
              ))}
              {users.length === 0 && (
                <tr>
                  <td colSpan="4">No users found.</td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </section>

      {isCreateModalOpen && (
        <div className="modal-backdrop" role="presentation">
          <section className="modal-panel figma-modal" role="dialog" aria-modal="true">
            <h2>CREATE USER</h2>
            <form onSubmit={handleCreateUser}>
              <div className="form-row">
                <label htmlFor="create-user-username">Username</label>
                <input
                  id="create-user-username"
                  required
                  value={createForm.username}
                  onChange={(event) => updateCreateForm("username", event.target.value)}
                />
              </div>
              <div className="form-row">
                <label htmlFor="create-user-password">Password</label>
                <PasswordInput
                  id="create-user-password"
                  required
                  value={createForm.password}
                  onChange={(event) => updateCreateForm("password", event.target.value)}
                />
                <small>{passwordRequirementText}</small>
              </div>
              <div className="form-row">
                <label htmlFor="create-user-role">Role</label>
                <select
                  id="create-user-role"
                  value={createForm.role}
                  onChange={(event) => updateCreateForm("role", event.target.value)}
                >
                  <option value="super_admin">Super Admin</option>
                  <option value="staff">Staff</option>
                </select>
              </div>
              <button className="figma-button" type="submit" disabled={isSubmitting}>
                {isSubmitting ? "CREATING..." : "CREATE"}
              </button>{" "}
              <button className="figma-button secondary" type="button" onClick={() => setIsCreateModalOpen(false)}>
                CANCEL
              </button>
            </form>
          </section>
        </div>
      )}

      {editingUser && (
        <div className="modal-backdrop" role="presentation">
          <section className="modal-panel figma-modal" role="dialog" aria-modal="true">
            <h2>EDIT USER</h2>
            <form onSubmit={handleSaveUser}>
              <div className="form-row">
                <label htmlFor="edit-user-username">Username</label>
                <input
                  id="edit-user-username"
                  required
                  value={editForm.username}
                  onChange={(event) => updateEditForm("username", event.target.value)}
                />
              </div>
              <div className="form-row">
                <label htmlFor="edit-user-password">Password</label>
                <PasswordInput
                  id="edit-user-password"
                  value={editForm.password}
                  onChange={(event) => updateEditForm("password", event.target.value)}
                />
                <small>{passwordRequirementText}</small>
              </div>
              <div className="form-row">
                <label htmlFor="edit-user-role">Role</label>
                <select
                  id="edit-user-role"
                  value={editForm.role}
                  onChange={(event) => updateEditForm("role", event.target.value)}
                >
                  <option value="super_admin">Super Admin</option>
                  <option value="staff">Staff</option>
                </select>
              </div>
              <div className="form-row">
                <label htmlFor="edit-user-status">Status</label>
                <select
                  id="edit-user-status"
                  value={editForm.is_active ? "active" : "inactive"}
                  onChange={(event) =>
                    updateEditForm("is_active", event.target.value === "active")
                  }
                >
                  <option value="active">active</option>
                  <option value="inactive">inactive</option>
                </select>
              </div>
              <button className="figma-button" type="submit" disabled={isSubmitting}>
                {isSubmitting ? "SAVING..." : "SAVE"}
              </button>{" "}
              <button className="figma-button secondary" type="button" onClick={() => setEditingUser(null)}>
                CANCEL
              </button>
            </form>
          </section>
        </div>
      )}

      {archiveTargetUser && (
        <div className="modal-backdrop" role="presentation">
          <section className="modal-panel confirm-modal figma-modal" role="dialog" aria-modal="true">
            <h2>ARCHIVE USER</h2>
            <p>
              Archive <strong>{archiveTargetUser.username}</strong>? Historical sessions
              and activity logs will remain linked to this username.
            </p>
            <div className="modal-actions">
              <button className="figma-button danger" type="button" onClick={handleDeleteUser}>
                ARCHIVE
              </button>
              <button
                className="figma-button secondary"
                type="button"
                onClick={() => setArchiveTargetUser(null)}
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
