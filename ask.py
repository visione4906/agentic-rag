"""Ask a question. The model decides whether and how to search.

This is the whole point of the project. There is no retrieval step here:
the question goes straight to the model with a tool attached, and the
model chooses whether to call it, what to call it with, and whether to
call it again. Retrieval is a decision the model makes, not a pipeline
stage that always fires.

Auth comes from the already-authenticated Claude Code CLI, so this needs
no API key, which is the same choice claimcheck made and for the same
reason: a key in a side project is a key to leak.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def claude_bin():
    """Resolve the CLI to a real executable path.

    On Windows the npm entrypoint is claude.CMD, not an .exe, and passing
    the bare name to CreateProcess fails with a WinError rather than a
    useful message. shutil.which resolves the extension via PATHEXT.
    """
    path = shutil.which("claude") or shutil.which("claude.cmd")
    if not path:
        raise SystemExit(
            "claude CLI not found on PATH. This project uses the "
            "already-authenticated Claude Code CLI instead of an API key."
        )
    return path

SYSTEM = (
    "You answer strictly from the indexed documentation. "
    "Call search_docs before answering anything that depends on what the "
    "documents say. If the passages do not contain the answer, say so "
    "plainly rather than filling the gap from general knowledge. "
    "Cite the chunk ids you used, in the form [chunk N]."
)


def build_config():
    cfg = {
        "mcpServers": {
            "ragdocs": {
                "command": sys.executable,
                "args": [os.path.join(HERE, "mcp_server.py")],
                "cwd": HERE,
            }
        }
    }
    fd, path = tempfile.mkstemp(suffix=".json", text=True)
    with os.fdopen(fd, "w") as f:
        json.dump(cfg, f)
    return path


CALL_LOG = os.path.join(HERE, "tool_calls.jsonl")


def ask(question, timeout=240, verbose=False):
    started = time.time()
    cfg = build_config()
    cmd = [
        claude_bin(), "-p", question,
        "--mcp-config", cfg,
        "--allowedTools", "mcp__ragdocs__search_docs",
        "--append-system-prompt", SYSTEM,
        "--max-turns", "8",
    ]
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout, cwd=HERE
        )
    finally:
        try:
            os.unlink(cfg)
        except OSError:
            pass

    # read back what the model actually did, from the server's own log
    calls = []
    if os.path.exists(CALL_LOG):
        with open(CALL_LOG, encoding="utf-8") as f:
            for line in f:
                try:
                    e = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if e.get("ts", 0) >= started:
                    calls.append(e)
    if verbose and proc.stderr:
        print(proc.stderr.strip(), file=sys.stderr)
    return proc.stdout.strip(), calls, proc.returncode


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="+")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args()
    q = " ".join(a.question)

    answer, calls, rc = ask(q, verbose=a.verbose)
    print(f"Q: {q}\n")
    print(f"tool calls the MODEL chose to make: {len(calls)}")
    for c in calls:
        print(f"  search_docs({c['query']!r}, k={c['k']}) -> chunks {c['hit_ids']}")
    print(f"\nA: {answer}")
    sys.exit(rc)
