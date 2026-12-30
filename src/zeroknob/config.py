"""Paths, the study config and a small helper to save results."""

from __future__ import annotations

import json
import subprocess
from datetime import UTC, datetime
from functools import cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"        # renders, embeddings, trained models (not committed)
RESULTS = ROOT / "results"  # CSV, tables and figures for the paper (not committed)
CACHE = ROOT / "cache"      # downloaded model checkpoints (not committed)
ENCODERS = ("laion", "msclap")


@cache
def load_config() -> dict:
    with open(ROOT / "configs" / "study.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def git_commit() -> str:
    """Current commit, with "-dirty" when there are uncommitted changes."""
    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout
    commit = git("rev-parse", "--short", "HEAD").strip() or "unknown"
    return commit + ("-dirty" if git("status", "--porcelain").strip() else "")


def machine() -> dict:
    """The hardware and software that ran a timed step, for reporting the timings.

    ``docker`` comes from ./zk (the version is only visible on the host).
    """
    import os
    import platform

    import torch

    cpu = next((line.split(":", 1)[1].strip()
                for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")), platform.processor() or "unknown")
    driver = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                            capture_output=True, text=True).stdout.split("\n")[0].strip()
    return {
        "cpu": cpu,
        "cpu_count": os.cpu_count(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
        "nvidia_driver": driver or "unknown",
        "cuda": torch.version.cuda,
        "torch": torch.__version__,
        "python": platform.python_version(),
        "docker": os.environ.get("ZK_DOCKER_VERSION") or "unknown",
    }


def save_json(path: Path, data: dict) -> None:
    """Write ``data`` with the commit and time that produced it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {"commit": git_commit(), "time": datetime.now(UTC).isoformat(), **data}
    path.write_text(json.dumps(record, indent=2) + "\n")
