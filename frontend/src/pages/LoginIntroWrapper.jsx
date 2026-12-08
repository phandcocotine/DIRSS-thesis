import { useEffect, useState } from "react";

import folderBody from "../assets/anim/folder-body.png";
import folderFlap from "../assets/anim/folder-flap.png";
import olfuSeal from "../assets/anim/olfu-seal.png";
import LoginPage from "./LoginPage.jsx";

const INTRO_DURATION_MS = 2600;
const LOGIN_INTRO_SESSION_KEY = "disciplinary_review_login_intro_seen";
const INTRO_DOT_COLUMNS = 18;
const INTRO_DOT_ROWS = 12;
const introDots = Array.from(
  { length: INTRO_DOT_COLUMNS * INTRO_DOT_ROWS },
  (_, index) => {
    const column = index % INTRO_DOT_COLUMNS;
    const row = Math.floor(index / INTRO_DOT_COLUMNS);
    return {
      id: `intro-dot-${row}-${column}`,
      column,
      row,
      x: 4 + column * (92 / (INTRO_DOT_COLUMNS - 1)),
      y: 6 + row * (88 / (INTRO_DOT_ROWS - 1)),
    };
  },
);
const introDotLines = introDots.flatMap((dot) => {
  const lines = [];
  if (dot.column < INTRO_DOT_COLUMNS - 1) {
    lines.push({
      id: `${dot.id}-right`,
      x1: dot.x,
      y1: dot.y,
      x2: introDots[dot.row * INTRO_DOT_COLUMNS + dot.column + 1].x,
      y2: dot.y,
    });
  }
  if (dot.row < INTRO_DOT_ROWS - 1) {
    lines.push({
      id: `${dot.id}-down`,
      x1: dot.x,
      y1: dot.y,
      x2: dot.x,
      y2: introDots[(dot.row + 1) * INTRO_DOT_COLUMNS + dot.column].y,
    });
  }
  return lines;
});

function getIntroDotTransform(dot, mousePosition) {
  if (!mousePosition.active) {
    return "translate(0px, 0px)";
  }
  const dx = dot.x - mousePosition.x;
  const dy = dot.y - mousePosition.y;
  const distance = Math.sqrt(dx * dx + dy * dy);
  const radius = 15;
  if (distance > radius || distance === 0) {
    return "translate(0px, 0px)";
  }
  const strength = (1 - distance / radius) * 18;
  return `translate(${((dx / distance) * strength).toFixed(2)}px, ${((dy / distance) * strength).toFixed(2)}px)`;
}

export default function LoginIntroWrapper() {
  const [introState, setIntroState] = useState(() =>
    window.matchMedia?.("(prefers-reduced-motion: reduce)").matches ||
    window.sessionStorage.getItem(LOGIN_INTRO_SESSION_KEY) === "true"
      ? "done"
      : "ready",
  );
  const [mousePosition, setMousePosition] = useState({
    active: false,
    x: 0,
    y: 0,
  });

  useEffect(() => {
    const prefersReducedMotion = window.matchMedia?.(
      "(prefers-reduced-motion: reduce)",
    ).matches;
    if (prefersReducedMotion) {
      window.sessionStorage.setItem(LOGIN_INTRO_SESSION_KEY, "true");
      setIntroState("done");
    }
  }, []);

  useEffect(() => {
    if (introState !== "opening") {
      return undefined;
    }

    const timeoutId = window.setTimeout(() => {
      window.sessionStorage.setItem(LOGIN_INTRO_SESSION_KEY, "true");
      setIntroState("done");
    }, INTRO_DURATION_MS);

    return () => {
      window.clearTimeout(timeoutId);
    };
  }, [introState]);

  function startIntro() {
    if (introState === "ready") {
      setIntroState("opening");
    }
  }

  function skipIntro() {
    window.sessionStorage.setItem(LOGIN_INTRO_SESSION_KEY, "true");
    setIntroState("done");
  }

  function handleIntroMouseMove(event) {
    const rect = event.currentTarget.getBoundingClientRect();
    setMousePosition({
      active: true,
      x: Number((((event.clientX - rect.left) / rect.width) * 100).toFixed(2)),
      y: Number((((event.clientY - rect.top) / rect.height) * 100).toFixed(2)),
    });
  }

  return (
    <div className="login-intro-shell">
      <div className={`login-intro-page ${introState === "done" ? "is-visible" : ""}`}>
        <LoginPage />
      </div>

      {introState !== "done" && (
        <section
          className={`login-intro-overlay ${introState === "opening" ? "is-opening" : ""}`}
          aria-label="Login introduction"
          onMouseMove={handleIntroMouseMove}
          onMouseLeave={() => setMousePosition({ active: false, x: 0, y: 0 })}
        >
          <div className="intro-dot-field" aria-hidden="true">
            <svg className="intro-dot-lines" viewBox="0 0 100 100" preserveAspectRatio="none">
              {introDotLines.map((line) => (
                <line
                  key={line.id}
                  x1={line.x1}
                  x2={line.x2}
                  y1={line.y1}
                  y2={line.y2}
                />
              ))}
            </svg>
            {introDots.map((dot) => (
              <span
                key={dot.id}
                style={{
                  "--dot-left": `${dot.x}%`,
                  "--dot-top": `${dot.y}%`,
                  "--dot-transform": getIntroDotTransform(dot, mousePosition),
                }}
              />
            ))}
          </div>
          <button className="login-intro-skip" type="button" onClick={skipIntro}>
            Skip intro
          </button>

          <div className="case-folder-stage">
            <div className="case-folder-aura" />
            <div className="case-folder-rings" aria-hidden="true" />
            <div className="case-folder-scan" aria-hidden="true" />
            <div className="case-folder-shadow" />
            <div className="case-folder">
              <div className="case-folder-backlight" />
              <div className="case-folder-document-glow" />
              <div className="case-folder-glint" />
              <img
                alt=""
                className="case-folder-flap"
                draggable="false"
                src={folderFlap}
              />
              <img
                alt=""
                className="case-folder-body"
                draggable="false"
                src={folderBody}
              />
              <button
                aria-label="Open login folder"
                className="case-folder-seal"
                type="button"
                onClick={startIntro}
              >
                <span className="case-folder-sparkle sparkle-one" />
                <span className="case-folder-sparkle sparkle-two" />
                <span className="case-folder-sparkle sparkle-three" />
                <span className="case-folder-sparkle sparkle-four" />
                <img alt="" draggable="false" src={olfuSeal} />
              </button>
            </div>
            <p className="case-folder-hint">Open case file</p>
          </div>
        </section>
      )}
    </div>
  );
}
