"""Helpers shared by the IO and embedding benchmarks."""

import json
import os
import platform
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from benchmarks.knn import cpu_model, total_ram_mib

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "benchmarks" / "results"
THREAD_VARIABLES = (
    "RAYON_NUM_THREADS",
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMBA_NUM_THREADS",
)
PACKAGES = ("anndata", "scanpy", "scbix", "numpy", "scipy", "manifolds-rs", "zarr")


def package_version(name: str) -> str | None:
    """Return an installed version, or None when the package is absent."""
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def machine_info() -> dict[str, Any]:
    """Describe the host and the packages under test."""
    return {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu": cpu_model(),
        "cpu_count": os.cpu_count(),
        "ram_total_mib": total_ram_mib(),
        "threads_env": {k: os.environ.get(k) for k in THREAD_VARIABLES},
        "versions": {name: package_version(name) for name in PACKAGES},
    }


def append(path: Path, record: dict[str, Any]) -> None:
    """Append one JSON record to a JSONL file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        handle.write(json.dumps(record, default=str) + "\n")


def worker(module: str, args: list[str], env: dict[str, str] | None = None) -> Any:
    """Run `python -m <module> worker ...` in a fresh process, parse its last line."""
    done = subprocess.run(
        [sys.executable, "-m", module, "worker", *args],
        capture_output=True,
        text=True,
        cwd=ROOT,
        env={**os.environ, **(env or {})},
        check=False,
    )
    if done.returncode != 0:
        raise RuntimeError(done.stderr.strip() or f"worker exited {done.returncode}")
    return json.loads(done.stdout.strip().splitlines()[-1])
