const { app, BrowserWindow, dialog } = require("electron");
const { spawn } = require("child_process");
const fs = require("fs");
const path = require("path");
const { assertBackendPortAvailable, stopBackend, waitForBackend } = require("./backend-startup.cjs");

const BACKEND_PORT = process.env.DESKTOP_PORT || "8765";
const BACKEND_URL = `http://127.0.0.1:${BACKEND_PORT}`;
let backendProcess = null;
let shutdownComplete = false;

function getBackendExecutablePath() {
  if (app.isPackaged) {
    return path.join(process.resourcesPath, "backend", "backend-server.exe");
  }

  if (process.env.BACKEND_EXE) {
    return process.env.BACKEND_EXE;
  }

  return path.resolve(__dirname, "..", "backend", "dist", "backend-server", "backend-server.exe");
}

function getBackendLaunchCommand() {
  const backendExe = getBackendExecutablePath();
  if (app.isPackaged || fs.existsSync(backendExe)) {
    return {
      command: backendExe,
      args: [],
      cwd: path.dirname(backendExe),
    };
  }

  return {
    command: process.env.PYTHON_EXE || "python",
    args: [path.resolve(__dirname, "..", "backend", "desktop_server.py")],
    cwd: path.resolve(__dirname, "..", "backend"),
  };
}

function startBackend() {
  const launch = getBackendLaunchCommand();
  const resourceRoot = app.isPackaged
    ? process.resourcesPath
    : path.resolve(__dirname, "..");
  const frontendDist = app.isPackaged
    ? path.join(process.resourcesPath, "frontend", "dist")
    : path.resolve(__dirname, "..", "frontend", "dist");
  const runtimeDir = path.join(app.getPath("userData"), "runtime");
  const bundledWhisperModel = path.join(
    resourceRoot,
    "backend",
    "models",
    "faster-whisper-medium",
  );
  const bundledQwenModel = path.join(
    resourceRoot,
    "backend",
    "models",
    "Qwen3-ASR-0.6B",
  );

  backendProcess = spawn(launch.command, launch.args, {
    cwd: launch.cwd,
    env: {
      ...process.env,
      DESKTOP_APP: "1",
      DESKTOP_PORT: BACKEND_PORT,
      APP_RESOURCE_ROOT: resourceRoot,
      FRONTEND_DIST_DIR: frontendDist,
      APP_RUNTIME_DIR: runtimeDir,
      APP_MEDIA_DIR: path.join(runtimeDir, "media"),
      // A packaged build must use its verified offline resources rather than
      // inheriting stale model settings from the destination computer.
      TRANSCRIPTION_ENGINE: app.isPackaged
        ? "whisper"
        : process.env.TRANSCRIPTION_ENGINE || "whisper",
      TRANSCRIPTION_FALLBACK_ENGINE: app.isPackaged
        ? "qwen3_asr"
        : process.env.TRANSCRIPTION_FALLBACK_ENGINE || "qwen3_asr",
      TRANSCRIPTION_MODEL_SIZE: app.isPackaged
        ? "medium"
        : process.env.TRANSCRIPTION_MODEL_SIZE || "medium",
      TRANSCRIPTION_MODEL_PATH: app.isPackaged
        ? bundledWhisperModel
        : process.env.TRANSCRIPTION_MODEL_PATH || bundledWhisperModel,
      TRANSCRIPTION_DEVICE: "cpu",
      TRANSCRIPTION_COMPUTE_TYPE: "int8",
      QWEN_ASR_MODEL_PATH: app.isPackaged
        ? bundledQwenModel
        : process.env.QWEN_ASR_MODEL_PATH || bundledQwenModel,
    },
    stdio: app.isPackaged ? "ignore" : "inherit",
    windowsHide: true,
  });

  return backendProcess;
}

async function createWindow() {
  await assertBackendPortAvailable(Number(BACKEND_PORT));
  const mainWindow = new BrowserWindow({
    width: 1440,
    height: 920,
    minWidth: 1180,
    minHeight: 760,
    backgroundColor: "#1f2a2e",
    autoHideMenuBar: true,
    webPreferences: {
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true,
    },
  });

  const startup = new AbortController();
  let starting = true;
  const backendStopped = (error) => {
    if (app.isQuitting) return;
    if (starting) startup.abort(error);
    else dialog.showErrorBox("Backend stopped", error.message);
  };

  const child = startBackend();
  child.once("error", backendStopped);
  child.once("exit", (code, signal) => {
    backendStopped(new Error(`The local backend exited (${signal ?? `code ${code}`}).`));
  });

  const startupPage = `<!doctype html><html lang="en"><meta charset="utf-8">
    <title>Disciplinary Review Support</title>
    <style>
      body { margin: 0; min-height: 100vh; display: grid; place-items: center;
        background: #1f2a2e; color: #fff; font: 1rem system-ui; text-align: center; }
      p { margin: 0; }
    </style>
    <main role="status"><h1>Starting Disciplinary Review Support</h1>
    <p>The first launch may take a few minutes.</p></main></html>`;
  await mainWindow.loadURL(`data:text/html;charset=utf-8,${encodeURIComponent(startupPage)}`);
  await waitForBackend(`${BACKEND_URL}/health`, { signal: startup.signal });
  if (app.isPackaged) await mainWindow.webContents.session.clearCache();
  await mainWindow.loadURL(BACKEND_URL);
  startup.signal.throwIfAborted();
  starting = false;
}

app.whenReady().then(() => {
  createWindow().catch((error) => {
    if (!app.isQuitting) {
      dialog.showErrorBox("Could not start app", error.message);
      app.quit();
    }
  });
});

app.on("before-quit", (event) => {
  if (shutdownComplete) return;
  event.preventDefault();
  if (app.isQuitting) return;
  app.isQuitting = true;
  stopBackend(backendProcess).catch((error) => {
    console.error("Could not stop the local backend process tree", error);
  }).finally(() => {
    shutdownComplete = true;
    app.quit();
  });
});

app.on("window-all-closed", () => {
  app.quit();
});
