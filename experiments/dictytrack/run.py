"""Experiment bookkeeping: timestamped run dirs, provenance, metrics."""
from __future__ import annotations

import datetime as dt
import json
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np

from .io import REPO


def _git(*args) -> str:
    try:
        return subprocess.check_output(["git", *args], cwd=REPO, text=True).strip()
    except Exception:
        return ""


def provenance(extra: dict | None = None) -> dict:
    return {
        "time": dt.datetime.now().isoformat(timespec="seconds"),
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain")),
        "python": sys.version.split()[0],
        "host": platform.node(),
        "argv": sys.argv,
        **(extra or {}),
    }


class _Enc(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, Path):
            return str(o)
        return super().default(o)


def dump_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, cls=_Enc))


def run_dir(exp_dir: Path, tag: str) -> Path:
    """experiments/<exp>/runs/<YYYYmmdd-HHMMSS>-<tag>/ (gitignored, tracked with DVC)."""
    d = exp_dir / "runs" / f"{dt.datetime.now():%Y%m%d-%H%M%S}-{tag}"
    d.mkdir(parents=True, exist_ok=False)
    return d
