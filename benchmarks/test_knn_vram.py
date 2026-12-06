"""Regression tests for the benchmark runner."""

import argparse
import json
import subprocess
import sys
from threading import Event

import numpy as np
import pytest
from numpy.typing import NDArray

from benchmarks import knn


def test_vram_peak_is_unavailable_after_sampling_failure(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    failed = Event()
    reads = iter(["10", "20"])

    def read_memory(cmd: list[str], *, text: bool) -> str:
        value = next(reads, None)
        if value is None:
            failed.set()
            raise subprocess.CalledProcessError(1, cmd)
        return value

    def run(
        args: argparse.Namespace, embedding: NDArray[np.float32]
    ) -> dict[str, float]:
        assert failed.wait(5), "VRAM sampler did not reach the failing read"
        return {"recall_at_k": 1.0}

    monkeypatch.setattr(subprocess, "check_output", read_memory)
    monkeypatch.setattr(knn, "run", run)
    monkeypatch.setattr(
        sys, "argv", ["knn.py", "sklearn", "--synthetic", "--gpu-memory", "0"]
    )
    knn.main()

    result = json.loads(capsys.readouterr().out)
    assert result["recall_at_k"] == 1.0
    assert result["gpu_vram_baseline_mib"] == 10
    assert result["gpu_vram_peak_mib"] is None
