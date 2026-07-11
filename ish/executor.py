"""Command execution — argv only, no shell, hard timeout from the registry.

Two transports:
  local — argv runs in ISH's own container (actions with no host)
  ssh   — argv runs on a registry-declared target as that target's dedicated
          low-privilege user. BatchMode + IdentitiesOnly + a pinned
          known_hosts file: no prompts, no agent surprises, no TOFU. The
          remote side enforces its own forced-command gate, so this hop is
          mutually distrustful by design.

The registry timeout covers the whole round trip, SSH included.
"""

import os
import shlex
import subprocess
import time


def _ssh_argv(argv: list, host: dict) -> list:
    key = os.environ.get("ISH_SSH_KEY", "/ssh/id_ed25519")
    known_hosts = os.environ.get("ISH_KNOWN_HOSTS", "/ssh/known_hosts")
    # sshd hands the remote side a single command string; quote each token so
    # enum-validated values can never grow into extra arguments or shell syntax
    remote_command = " ".join(shlex.quote(t) for t in argv)
    return [
        "ssh",
        "-i", key,
        "-o", "BatchMode=yes",
        "-o", "IdentitiesOnly=yes",
        "-o", f"UserKnownHostsFile={known_hosts}",
        "-o", "StrictHostKeyChecking=yes",
        "-o", "ConnectTimeout=5",
        f"{host['user']}@{host['address']}",
        "--",
        remote_command,
    ]


def execute(argv: list, timeout: float, host: dict | None = None) -> dict:
    if host is not None:
        argv = _ssh_argv(argv, host)
    start = time.monotonic()
    try:
        proc = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
        result = {
            "status": "completed",
            "exit_code": proc.returncode,
            "stdout": proc.stdout.strip(),
            "stderr": proc.stderr.strip(),
        }
    except subprocess.TimeoutExpired:
        result = {
            "status": "timeout",
            "exit_code": None,
            "stdout": "",
            "stderr": f"timed out after {timeout}s",
        }
    except OSError as exc:
        result = {
            "status": "error",
            "exit_code": None,
            "stdout": "",
            "stderr": str(exc),
        }
    result["duration_ms"] = round((time.monotonic() - start) * 1000, 1)
    return result
