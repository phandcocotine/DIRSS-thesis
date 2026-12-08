const { execFile } = require("node:child_process");
const { createServer } = require("node:net");
const path = require("node:path");
const { performance } = require("node:perf_hooks");
const { setTimeout: delay } = require("node:timers/promises");
const { promisify } = require("node:util");

async function stopBackend(child) {
  if (!child?.pid || child.exitCode !== null || child.signalCode !== null) return;
  if (process.platform !== "win32") {
    child.kill();
    return;
  }

  const taskkill = path.join(process.env.SystemRoot, "System32", "taskkill.exe");
  try {
    await promisify(execFile)(taskkill, ["/PID", String(child.pid), "/T", "/F"], {
      windowsHide: true,
      timeout: 10_000,
    });
  } catch (error) {
    if (child.exitCode !== null || child.signalCode !== null) return;
    child.kill();
    throw error;
  }
}

async function waitForBackend(url, { signal, timeoutMs = 180_000, intervalMs = 500 } = {}) {
  const deadline = performance.now() + timeoutMs;
  while (performance.now() < deadline) {
    signal?.throwIfAborted();
    const remaining = Math.ceil(deadline - performance.now());
    const probeTimeout = AbortSignal.timeout(Math.max(1, Math.min(1000, remaining)));
    try {
      const response = await fetch(url, {
        redirect: "error",
        signal: signal ? AbortSignal.any([signal, probeTimeout]) : probeTimeout,
      });
      await response.body?.cancel();
      signal?.throwIfAborted();
      if (response.status === 200) return;
    } catch {
      signal?.throwIfAborted();
    }
    const pause = Math.min(intervalMs, deadline - performance.now());
    if (pause > 0) {
      await delay(pause, undefined, { signal }).catch((error) => {
        throw signal?.reason ?? error;
      });
    }
  }
  throw new Error("Backend did not start in time. It took longer than expected to prepare the local app.");
}

async function assertBackendPortAvailable(port) {
  const probe = createServer();
  try {
    await new Promise((resolve, reject) => {
      probe.once("error", reject);
      probe.listen(port, "127.0.0.1", resolve);
    });
  } catch (error) {
    if (error.code === "EADDRINUSE") {
      throw new Error(`Local port ${port} is already in use. Close the other copy of Disciplinary Review Support and reopen this one.`);
    }
    throw error;
  }
  await new Promise((resolve) => probe.close(resolve));
}

module.exports = { assertBackendPortAvailable, stopBackend, waitForBackend };

