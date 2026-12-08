const CURRENT_USER_STORAGE_KEY = "review_support_current_user";

export function getCurrentUser() {
  try {
    const storedUser = window.localStorage.getItem(CURRENT_USER_STORAGE_KEY);
    return storedUser ? JSON.parse(storedUser) : null;
  } catch {
    return null;
  }
}

export function setCurrentUser(user) {
  window.localStorage.setItem(CURRENT_USER_STORAGE_KEY, JSON.stringify(user));
}

export function clearCurrentUser() {
  window.localStorage.removeItem(CURRENT_USER_STORAGE_KEY);
}

export function isAuthenticated() {
  return Boolean(getCurrentUser());
}

export function isSuperAdmin() {
  return getCurrentUser()?.role === "super_admin";
}

export function isStaff() {
  return getCurrentUser()?.role === "staff";
}

export function formatRoleLabel(role) {
  if (role === "super_admin") {
    return "Super Admin";
  }
  if (role === "staff") {
    return "Staff";
  }
  return "Unknown";
}
