from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import time


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def object_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def event(path, kind, **fields):
    with open(path, "a") as f:
        f.write(json.dumps({"time_unix": time.time(), "event": kind, **fields}, allow_nan=False) + "\n")


def command_json(argv, payload, *, timeout=600):
    """Trusted, configured adapter command. Never executes model-generated code."""
    if not isinstance(argv, list) or not argv or not all(isinstance(x, str) for x in argv):
        raise ValueError("adapter_command must be a nonempty argv list")
    result = subprocess.run(argv, input=json.dumps(payload, allow_nan=False), text=True,
                            capture_output=True, timeout=timeout, check=False)
    if result.returncode:
        raise RuntimeError(f"Adapter exited {result.returncode}: {result.stderr[-2000:]}")
    try:
        response = json.loads(result.stdout)
    except ValueError as exc:
        raise ValueError("Adapter stdout must contain exactly one JSON object; logs go to stderr") from exc
    if not isinstance(response, dict):
        raise ValueError("Adapter response must be an object")
    return response
