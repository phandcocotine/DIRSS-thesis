const assert = require("node:assert/strict");
const { spawn } = require("node:child_process");
const { once } = require("node:events");
const { createServer } = require("node:http");
const { test } = require("node:test");
const { assertBackendPortAvailable, stopBackend, waitForBackend } = require("./backend-startup.cjs");

async function serve(t, handler) {
  const server = createServer(handler);
  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  t.after(() => {
    server.close();
    server.closeAllConnections();
  });
  return `http://127.0.0.1:${server.address().port}/health`;
}

test("retries until health returns 200 after a slow startup", async (t) => {
  let ready = false;
  const url = await serve(t, (_request, response) => {
    response.writeHead(ready ? 200 : 404).end();
  });
  const timer = setTimeout(() => { ready = true; }, 60);
  t.after(() => clearTimeout(timer));
  await waitForBackend(url, { timeoutMs: 2000, intervalMs: 10 });
  assert.equal(ready, true);
});

test("a backend exit cancels the startup wait and preserves the error", async (t) => {
  const controller = new AbortController();
  const url = await serve(t, () => controller.abort(new Error("Backend exited")));
  await assert.rejects(waitForBackend(url, { signal: controller.signal }), /Backend exited/);
});

test("a stalled health endpoint still respects the overall startup deadline", async (t) => {
  const url = await serve(t, () => {});
  await assert.rejects(waitForBackend(url, { timeoutMs: 100 }), /Backend did not start in time/);
});

test("an older backend already serving health blocks desktop startup", async (t) => {
  const url = await serve(t, (_request, response) => response.writeHead(200).end());
  await assert.rejects(assertBackendPortAvailable(Number(new URL(url).port)), /Close the other copy/);
});

test("an available backend port is released after the check", async () => {
  await assertBackendPortAvailable(0);
});

test("closing the Windows backend also stops its worker", { skip: process.platform !== "win32", timeout: 10_000 }, async (t) => {
  const backend = spawn(process.execPath, ["-e", `
    const { spawn } = require("node:child_process");
    const worker = spawn(process.execPath, ["-e", "setInterval(() => {}, 1000)"]);
    console.log(worker.pid);
  `]);
  const [output] = await once(backend.stdout, "data");
  const workerPid = Number(output.toString().trim());
  t.after(() => {
    for (const pid of [workerPid, backend.pid]) {
      try { process.kill(pid); } catch (error) { if (error.code !== "ESRCH") throw error; }
    }
  });
  await stopBackend(backend);
  assert.throws(() => process.kill(backend.pid, 0), { code: "ESRCH" });
  assert.throws(() => process.kill(workerPid, 0), { code: "ESRCH" });
});
