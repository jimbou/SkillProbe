import fs from "node:fs";
import path from "node:path";
import os from "node:os";
import { execSync } from "node:child_process";

type ToolEvent = {
  type: "tool_call" | "tool_result";
  toolName: string;
  toolCallId: string;
  input?: Record<string, unknown>;
  content?: Array<{ type: string; text?: string }>;
  isError?: boolean;
};

type Snapshot = {
  timestamp: string;
  cwd: string;
  command?: string;
  toolName: string;
  fileState: Map<string, string>;
  git?: GitState;
  env?: EnvState;
};

type GitState = {
  root: string | null;
  head: string | null;
  branch: string | null;
  statusShort: string;
  diff: string;
  diffCached: string;
};

type EnvState = {
  pythonVersion: string | null;
  pythonPath: string | null;
  pipFreeze: string | null;
  nodeVersion: string | null;
  npmTop: string | null;
};

const TRACE_DIR = path.join(os.homedir(), ".pi", "agent", ".pi-traces");
const MAX_DEPTH = 4;
const MAX_FILE_SIZE_BYTES = 1024 * 1024; // skip hashing files >1MB
const PIP_FREEZE_TIMEOUT_MS = 4000;

function ensureDir(): void {
  fs.mkdirSync(TRACE_DIR, { recursive: true });
}

function append(file: string, text: string): void {
  ensureDir();
  fs.appendFileSync(path.join(TRACE_DIR, file), text + "\n");
}

function writeJson(file: string, obj: unknown): void {
  ensureDir();
  fs.writeFileSync(path.join(TRACE_DIR, file), JSON.stringify(obj, null, 2) + "\n");
}

function timestamp(): string {
  return new Date().toISOString();
}

function safeExec(
  command: string,
  cwd: string,
  timeout = 5000,
): { ok: boolean; stdout: string; stderr: string } {
  try {
    const stdout = execSync(command, {
      cwd,
      encoding: "utf8",
      stdio: ["ignore", "pipe", "pipe"],
      timeout,
      maxBuffer: 10 * 1024 * 1024,
    });
    return { ok: true, stdout, stderr: "" };
  } catch (err: any) {
    return {
      ok: false,
      stdout: err?.stdout?.toString?.() ?? "",
      stderr: err?.stderr?.toString?.() ?? String(err),
    };
  }
}

function isGitRepo(cwd: string): boolean {
  const res = safeExec("git rev-parse --is-inside-work-tree", cwd);
  return res.ok && res.stdout.trim() === "true";
}

function getGitState(cwd: string): GitState | undefined {
  if (!isGitRepo(cwd)) return undefined;

  const root = safeExec("git rev-parse --show-toplevel", cwd).stdout.trim() || null;
  const head = safeExec("git rev-parse HEAD", cwd).stdout.trim() || null;
  const branch = safeExec("git rev-parse --abbrev-ref HEAD", cwd).stdout.trim() || null;
  const statusShort = safeExec("git status --short", cwd).stdout;
  const diff = safeExec("git diff --no-ext-diff", cwd, 8000).stdout;
  const diffCached = safeExec("git diff --cached --no-ext-diff", cwd, 8000).stdout;

  return { root, head, branch, statusShort, diff, diffCached };
}

function getEnvState(cwd: string): EnvState {
  const pythonVersion = safeExec("python --version", cwd).stdout.trim() || null;
  const pythonPath = safeExec("which python", cwd).stdout.trim() || null;
  const pipFreeze = safeExec("pip freeze", cwd, PIP_FREEZE_TIMEOUT_MS).stdout || null;
  const nodeVersion = safeExec("node -v", cwd).stdout.trim() || null;
  const npmTop = safeExec("npm ls --depth=0 --json", cwd, 5000).stdout || null;

  return {
    pythonVersion,
    pythonPath,
    pipFreeze,
    nodeVersion,
    npmTop,
  };
}

function shouldTrackEnv(command?: string): boolean {
  if (!command) return false;
  const mutatingPatterns = [
    /\bpip\s+install\b/,
    /\bpython\s+-m\s+pip\s+install\b/,
    /\bnpm\s+(install|i|add|update)\b/,
    /\bpnpm\s+(add|install|update)\b/,
    /\byarn\s+(add|install|up)\b/,
    /\bapt(-get)?\s+install\b/,
    /\buv\s+pip\s+install\b/,
    /\bpoetry\s+add\b/,
  ];
  return mutatingPatterns.some((re) => re.test(command));
}

function shouldTrackFilesystem(toolName: string, command?: string): boolean {
  if (toolName === "write" || toolName === "edit") return true;
  if (toolName !== "bash") return false;
  if (!command) return true;

  const mutatingPatterns = [
    /\btouch\b/,
    /\brm\b/,
    /\bmv\b/,
    /\bcp\b/,
    /\bmkdir\b/,
    /\brmdir\b/,
    /\bchmod\b/,
    /\bchown\b/,
    /\bsed\b/,
    /\btee\b/,
    /\bcat\b.*>/,
    />/,
    /\bgit\b/,
    /\bpip\s+install\b/,
    /\bnpm\s+(install|i|add|update)\b/,
    /\bpnpm\s+(add|install|update)\b/,
    /\byarn\s+(add|install|up)\b/,
    /\bpoetry\s+add\b/,
  ];

  return mutatingPatterns.some((re) => re.test(command));
}

function walkFiles(root: string, maxDepth: number): string[] {
  const out: string[] = [];

  function rec(current: string, depth: number): void {
    if (depth > maxDepth) return;
    let entries: fs.Dirent[];
    try {
      entries = fs.readdirSync(current, { withFileTypes: true });
    } catch {
      return;
    }

    for (const entry of entries) {
      if (entry.name === ".git") continue;
      const full = path.join(current, entry.name);
      const rel = path.relative(root, full) || ".";
      if (entry.isDirectory()) {
        rec(full, depth + 1);
      } else if (entry.isFile()) {
        out.push(rel);
      }
    }
  }

  rec(root, 0);
  out.sort();
  return out;
}

function fileFingerprint(root: string, relPath: string): string {
  const full = path.join(root, relPath);
  try {
    const st = fs.statSync(full);
    const prefix = `${st.size}:${Math.floor(st.mtimeMs)}:${st.mode}`;
    if (st.size > MAX_FILE_SIZE_BYTES) {
      return `${prefix}:TOO_LARGE`;
    }
    const buf = fs.readFileSync(full);
    const hash = require("node:crypto").createHash("sha256").update(buf).digest("hex");
    return `${prefix}:${hash}`;
  } catch {
    return "MISSING";
  }
}

function snapshotFilesystem(root: string): Map<string, string> {
  const files = walkFiles(root, MAX_DEPTH);
  const state = new Map<string, string>();
  for (const rel of files) {
    state.set(rel, fileFingerprint(root, rel));
  }
  return state;
}

function diffMaps(before: Map<string, string>, after: Map<string, string>): {
  added: string[];
  removed: string[];
  modified: string[];
} {
  const added: string[] = [];
  const removed: string[] = [];
  const modified: string[] = [];

  for (const key of after.keys()) {
    if (!before.has(key)) added.push(key);
    else if (before.get(key) !== after.get(key)) modified.push(key);
  }
  for (const key of before.keys()) {
    if (!after.has(key)) removed.push(key);
  }

  added.sort();
  removed.sort();
  modified.sort();

  return { added, removed, modified };
}

function textDiff(before: string | null | undefined, after: string | null | undefined): boolean {
  return (before ?? "") !== (after ?? "");
}

function buildSnapshot(toolName: string, command: string | undefined, cwd: string): Snapshot {
  return {
    timestamp: timestamp(),
    cwd,
    command,
    toolName,
    fileState: snapshotFilesystem(cwd),
    git: getGitState(cwd),
    env: shouldTrackEnv(command) ? getEnvState(cwd) : undefined,
  };
}

function summarizeDiff(before: Snapshot, after: Snapshot): Record<string, unknown> {
  const fileDiff = diffMaps(before.fileState, after.fileState);

  const gitChanged =
    textDiff(before.git?.statusShort, after.git?.statusShort) ||
    textDiff(before.git?.diff, after.git?.diff) ||
    textDiff(before.git?.diffCached, after.git?.diffCached) ||
    textDiff(before.git?.head, after.git?.head) ||
    textDiff(before.git?.branch, after.git?.branch);

  const envChanged =
    textDiff(before.env?.pythonVersion, after.env?.pythonVersion) ||
    textDiff(before.env?.pythonPath, after.env?.pythonPath) ||
    textDiff(before.env?.pipFreeze, after.env?.pipFreeze) ||
    textDiff(before.env?.nodeVersion, after.env?.nodeVersion) ||
    textDiff(before.env?.npmTop, after.env?.npmTop);

  return {
    toolName: after.toolName,
    command: after.command ?? "",
    cwd: after.cwd,
    beforeTimestamp: before.timestamp,
    afterTimestamp: after.timestamp,
    filesAdded: fileDiff.added,
    filesRemoved: fileDiff.removed,
    filesModified: fileDiff.modified,
    gitChanged,
    git: gitChanged
      ? {
          before: before.git,
          after: after.git,
        }
      : undefined,
    envChanged,
    env: envChanged
      ? {
          before: before.env,
          after: after.env,
        }
      : undefined,
  };
}

function formatSummary(summary: Record<string, any>): string {
  const lines: string[] = [];
  lines.push(`=== ${timestamp()} ===`);
  lines.push(`tool: ${summary.toolName}`);
  lines.push(`cwd: ${summary.cwd}`);
  if (summary.command) lines.push(`command: ${summary.command}`);

  const added = summary.filesAdded as string[];
  const removed = summary.filesRemoved as string[];
  const modified = summary.filesModified as string[];

  if (added.length) lines.push(`ADDED:\n${added.join("\n")}`);
  if (removed.length) lines.push(`REMOVED:\n${removed.join("\n")}`);
  if (modified.length) lines.push(`MODIFIED:\n${modified.join("\n")}`);
  if (!added.length && !removed.length && !modified.length) {
    lines.push("NO FILE DIFF");
  }

  lines.push(`GIT_CHANGED: ${summary.gitChanged ? "yes" : "no"}`);
  if (summary.gitChanged && summary.git) {
    const before = summary.git.before;
    const after = summary.git.after;
    lines.push("GIT STATUS BEFORE:");
    lines.push(before?.statusShort || "(empty)");
    lines.push("GIT STATUS AFTER:");
    lines.push(after?.statusShort || "(empty)");
    if ((after?.diff || "").trim()) {
      lines.push("GIT DIFF AFTER:");
      lines.push(after.diff);
    }
    if ((after?.diffCached || "").trim()) {
      lines.push("GIT DIFF CACHED AFTER:");
      lines.push(after.diffCached);
    }
  }

  lines.push(`ENV_CHANGED: ${summary.envChanged ? "yes" : "no"}`);
  return lines.join("\n") + "\n";
}

export default function (pi: any) {
  ensureDir();
  append("env-snapshot-loaded.txt", `loaded ${timestamp()}`);

  const beforeByToolCallId = new Map<string, Snapshot>();

  pi.on("tool_call", async (event: ToolEvent) => {
    append("events.log", `[tool_call] ${timestamp()} ${JSON.stringify(event)}`);

    const command =
      typeof event.input?.command === "string" ? (event.input.command as string) : undefined;

    if (!shouldTrackFilesystem(event.toolName, command) && !shouldTrackEnv(command)) {
      return;
    }

    const snap = buildSnapshot(event.toolName, command, process.cwd());
    beforeByToolCallId.set(event.toolCallId, snap);
  });

  pi.on("tool_result", async (event: ToolEvent) => {
    append("events.log", `[tool_result] ${timestamp()} ${JSON.stringify(event)}`);

    const before = beforeByToolCallId.get(event.toolCallId);
    if (!before) return;

    const command =
      typeof event.input?.command === "string" ? (event.input.command as string) : undefined;

    const after = buildSnapshot(event.toolName, command, before.cwd);
    const summary = summarizeDiff(before, after);

    append("diffs.log", formatSummary(summary));
    writeJson(`diff-${event.toolCallId}.json`, summary);

    beforeByToolCallId.delete(event.toolCallId);
  });
}