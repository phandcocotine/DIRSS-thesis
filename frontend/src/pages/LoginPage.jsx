import { useState } from "react";
import { useLocation, useNavigate } from "react-router-dom";
import PasswordInput from "../components/PasswordInput.jsx";

import { loginUser, resetPassword } from "../api/client.js";
import { figmaAssets } from "../assets/figmaAssets.js";
import { passwordRequirementText } from "../auth/passwordRules.js";
import { setCurrentUser } from "../auth/currentUser.js";

const LOGIN_DOT_COLUMNS = 18;
const LOGIN_DOT_ROWS = 12;
const loginDots = Array.from(
  { length: LOGIN_DOT_COLUMNS * LOGIN_DOT_ROWS },
  (_, index) => {
    const column = index % LOGIN_DOT_COLUMNS;
    const row = Math.floor(index / LOGIN_DOT_COLUMNS);
    return {
      id: `login-dot-${row}-${column}`,
      column,
      row,
      x: 4 + column * (92 / (LOGIN_DOT_COLUMNS - 1)),
      y: 6 + row * (88 / (LOGIN_DOT_ROWS - 1)),
    };
  },
);
const loginDotLines = loginDots.flatMap((dot) => {
  const lines = [];
  if (dot.column < LOGIN_DOT_COLUMNS - 1) {
    lines.push({
      id: `${dot.id}-right`,
      x1: dot.x,
      y1: dot.y,
      x2: loginDots[dot.row * LOGIN_DOT_COLUMNS + dot.column + 1].x,
      y2: dot.y,
    });
  }
  if (dot.row < LOGIN_DOT_ROWS - 1) {
    lines.push({
      id: `${dot.id}-down`,
      x1: dot.x,
      y1: dot.y,
      x2: dot.x,
      y2: loginDots[(dot.row + 1) * LOGIN_DOT_COLUMNS + dot.column].y,
    });
  }
  return lines;
});

function getDotTransform(dot, mousePosition) {
  if (!mousePosition.active) {
    return "translate(0px, 0px)";
  }
  const dx = dot.x - mousePosition.x;
  const dy = dot.y - mousePosition.y;
  const distance = Math.sqrt(dx * dx + dy * dy);
  const radius = 16;
  if (distance > radius || distance === 0) {
    return "translate(0px, 0px)";
  }
  const strength = (1 - distance / radius) * 18;
  return `translate(${((dx / distance) * strength).toFixed(2)}px, ${((dy / distance) * strength).toFixed(2)}px)`;
}

export default function LoginPage() {
  const navigate = useNavigate();
  const { state } = useLocation();
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [isLoggingIn, setIsLoggingIn] = useState(false);
  const [isResettingPassword, setIsResettingPassword] = useState(false);
  const [message, setMessage] = useState("");
  const [errorMessage, setErrorMessage] = useState("");
  const [loginErrorTick, setLoginErrorTick] = useState(0);
  const [mousePosition, setMousePosition] = useState({ active: false, x: 0, y: 0 });

  function handleLoginMouseMove(event) {
    const rect = event.currentTarget.getBoundingClientRect();
    setMousePosition({
      active: true,
      x: Number((((event.clientX - rect.left) / rect.width) * 100).toFixed(2)),
      y: Number((((event.clientY - rect.top) / rect.height) * 100).toFixed(2)),
    });
  }

  function handleLogin(event) {
    event.preventDefault();
    setIsLoggingIn(true);
    setMessage("");
    setErrorMessage("");

    loginUser({ username, password })
      .then((user) => {
        setCurrentUser(user);
        const returnTo = state?.returnTo;
        navigate(user.role === "super_admin" && returnTo?.startsWith("/interview/setup/")
          ? returnTo : "/dashboard", { replace: true });
      })
      .catch((error) => {
        setErrorMessage(error.message);
        setLoginErrorTick((currentTick) => currentTick + 1);
      })
      .finally(() => {
        setIsLoggingIn(false);
      });
  }

  function handleForgotPassword() {
    const trimmedUsername = username.trim();
    setMessage("");
    setErrorMessage("");

    if (!trimmedUsername) {
      setErrorMessage("Enter your username before resetting the password.");
      return;
    }

    setIsResettingPassword(true);
    resetPassword(trimmedUsername)
      .then((resetResponse) => {
        setMessage(
          `Password reset. Use the default password: ${resetResponse.default_password}`,
        );
      })
      .catch((error) => {
        setErrorMessage(error.message);
      })
      .finally(() => {
        setIsResettingPassword(false);
      });
  }

  return (
    <main
      className="login-page"
      onMouseMove={handleLoginMouseMove}
      onMouseLeave={() => setMousePosition({ active: false, x: 0, y: 0 })}
    >
      <div className="login-dot-field" aria-hidden="true">
        <svg className="login-dot-lines" viewBox="0 0 100 100" preserveAspectRatio="none">
          {loginDotLines.map((line) => (
            <line
              key={line.id}
              x1={line.x1}
              x2={line.x2}
              y1={line.y1}
              y2={line.y2}
            />
          ))}
        </svg>
        {loginDots.map((dot) => (
          <span
            key={dot.id}
            style={{
              "--dot-left": `${dot.x}%`,
              "--dot-top": `${dot.y}%`,
              "--dot-transform": getDotTransform(dot, mousePosition),
            }}
          />
        ))}
      </div>
      <section
        className={`login-brand-panel ${loginErrorTick > 0 ? "login-panel-shake" : ""}`}
        key={`brand-${loginErrorTick}`}
      >
        <div className="login-logo-frame">
          <img src={figmaAssets.logo} alt="" />
        </div>
        <h1>DISCIPLINARY INTERVIEW REVIEW-SUPPORT SYSTEM</h1>
        <p className="login-brand-meta" aria-label="System scope">
          Case review | Live session support | Post-session analytics
        </p>
      </section>

      <section
        className={`login-form-panel ${loginErrorTick > 0 ? "login-panel-shake" : ""}`}
        key={`form-${loginErrorTick}`}
      >
        <div className="login-form-header">
          <p>Authorized access</p>
          <h2>LOG IN</h2>
        </div>
        <form className="login-form" onSubmit={handleLogin}>
          <div className="form-row">
            <label htmlFor="username">Username</label>
            <input
              autoComplete="username"
              id="username"
              name="username"
              required
              type="text"
              value={username}
              onChange={(event) => setUsername(event.target.value)}
            />
          </div>

          <div className="form-row">
            <label htmlFor="password">Password</label>
            <PasswordInput
              autoComplete="current-password"
              id="password"
              name="password"
              required
              value={password}
              onChange={(event) => setPassword(event.target.value)}
            />
            <small>{passwordRequirementText}</small>
          </div>

          {state?.returnTo && <p>Sign in again to confirm recording consent and continue setup.</p>}
          {message && <p>{message}</p>}
          {errorMessage && <p role="alert">{errorMessage}</p>}

          <button className="figma-button login-submit" type="submit" disabled={isLoggingIn}>
            {isLoggingIn ? "LOGGING IN..." : "LOGIN"}
          </button>
          <button
            className="login-reset-button"
            type="button"
            disabled={isResettingPassword}
            onClick={handleForgotPassword}
          >
            {isResettingPassword ? "RESETTING..." : "Forgot password"}
          </button>
        </form>
      </section>
    </main>
  );
}
