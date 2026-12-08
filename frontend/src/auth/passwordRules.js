export const passwordRequirementText =
  "Use at least 8 characters with letters and numbers only.";

export function getPasswordValidationError(password) {
  if (password.length < 8) {
    return "Password must be at least 8 characters long.";
  }
  if (!/^[A-Za-z0-9]+$/.test(password)) {
    return "Password may contain letters and numbers only.";
  }
  return "";
}
