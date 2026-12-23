#!/usr/bin/env node
"use strict";

const { spawn, spawnSync } = require("child_process");
const path = require("path");
const { isatty } = require("node:tty");

const SCRIPT_PATH = path.join(__dirname, "..", "python", "gguf_check.py");
const userArgs = process.argv.slice(2);

function isGermanRequested(args) {
  // The last language option wins, as in the Python script.
  let german = false;
  for (let i = 0; i < args.length; i += 1) {
    const tok = args[i];
    if (tok === "--") break;
    if (tok === "-de" || tok === "--de" || tok === "--lang=de" || tok === "--language=de") german = true;
    else if (tok === "-en" || tok === "--en" || tok === "--lang=en" || tok === "--language=en") german = false;
    else if (tok === "--lang" || tok === "--language") german = args[i + 1] === "de";
  }
  return german;
}

function shouldAutoTui(args) {
  let i = 0;
  while (i < args.length) {
    const tok = args[i];
    if (tok === "-de" || tok === "--de" || tok === "-en" || tok === "--en" || tok === "--no-color") {
      i += 1;
      continue;
    }
    if (tok === "--lang" || tok === "--language") {
      if (i + 1 < args.length) {
        i += 2;
        continue;
      }
      return false;
    }
    if (tok.startsWith("--lang=") || tok.startsWith("--language=")) {
      i += 1;
      continue;
    }
    return false;
  }
  return true;
}

function findPython() {
  const candidates = [];
  if (process.env.GGUF_CHECK_PYTHON) {
    candidates.push({ cmd: process.env.GGUF_CHECK_PYTHON, prefix: [] });
  }
  else if (process.platform === "win32") {
    candidates.push(
      { cmd: "py", prefix: ["-3"] },
      { cmd: "python", prefix: [] },
      { cmd: "python3", prefix: [] }
    );
  } else {
    candidates.push(
      { cmd: "python3", prefix: [] },
      { cmd: "python", prefix: [] }
    );
  }

  const probe = "import sys; raise SystemExit(0 if sys.version_info >= (3, 8) else 1)";
  for (const cand of candidates) {
    try {
      const res = spawnSync(cand.cmd, [...cand.prefix, "-c", probe], {
        stdio: "ignore",
        windowsHide: true,
        timeout: 5000,
      });
      if (res.status === 0 && !res.error) {
        return cand;
      }
    } catch (_) {
      // Try next candidate
    }
  }
  return null;
}

const py = findPython();
if (!py) {
  const de = isGermanRequested(userArgs);
  if (process.env.GGUF_CHECK_PYTHON) {
    console.error(de ? "GGUF_CHECK_PYTHON ist kein nutzbares Python ab 3.8." : "GGUF_CHECK_PYTHON must point to a working Python 3.8+ interpreter.");
    process.exit(127);
  }
  const installHint =
    process.platform === "darwin"
      ? "  macOS:   brew install python3   (https://www.python.org/downloads/)"
      : process.platform === "win32"
        ? "  Windows: winget install Python.Python.3.12   (https://www.python.org/downloads/)"
        : `  Linux:   sudo apt install python3   (${de ? "oder über deine Paketverwaltung" : "or your distro package manager"})`;

  if (de) {
    console.error("Fehler: gguf-check benötigt Python 3.8 oder neuer (keine pip-Pakete nötig).");
    console.error("Bitte installiere Python 3 und starte den Befehl erneut:");
    console.error(installHint);
  } else {
    console.error("Error: gguf-check requires Python 3.8 or newer (zero pip packages needed).");
    console.error("Please install Python 3 and run the command again:");
    console.error(installHint);
  }
  process.exit(127);
}

const finalArgs = [...py.prefix, SCRIPT_PATH];
if (shouldAutoTui(userArgs) && isatty(0) && isatty(1)) {
  finalArgs.push("--tui");
}
finalArgs.push(...userArgs);

const childEnv = Object.assign({}, process.env);
if (!childEnv.PYTHONUTF8 && process.platform === "win32") {
  childEnv.PYTHONUTF8 = "1";
}

// Let the Python TUI handle Ctrl+C cleanly and restore terminal state.
const noop = () => {};
process.on("SIGINT", noop);

// Wait for terminal restoration before yielding the foreground job to the shell.
// The first SIGUSR2 reports that the TUI handles Ctrl+Z, later ones that it stops.
// Until then, and in scans without the TUI, Ctrl+Z stops both processes as usual.
if (process.platform !== "win32" && isatty(0)) {
  let ready = false;
  childEnv.GGUF_CHECK_JOB_PARENT = String(process.pid);
  process.on("SIGUSR2", () => {
    if (ready) process.kill(process.pid, "SIGSTOP");
    else process.on("SIGTSTP", noop);
    ready = true;
  });
}
const child = spawn(py.cmd, finalArgs, {
  stdio: "inherit",
  env: childEnv,
  windowsHide: false,
});

for (const name of ["SIGTERM", "SIGHUP"]) {
  process.on(name, () => {
    if (child.exitCode === null && child.signalCode === null) child.kill(name);
  });
}

child.on("error", (err) => {
  const text = isGermanRequested(userArgs) ? "Python konnte nicht gestartet werden" : "Failed to launch Python";
  console.error(`${text} (${py.cmd}): ${err.message}`);
  process.exit(2);
});

child.on("exit", (code, signal) => {
  process.removeListener("SIGINT", noop);
  if (signal) {
    const number = require("node:os").constants.signals[signal];
    process.exit(number ? 128 + number : 2);
  }
  process.exit(typeof code === "number" ? code : 2);
});
