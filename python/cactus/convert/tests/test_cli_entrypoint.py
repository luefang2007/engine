from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


def _env_with_python_root() -> dict[str, str]:
    python_root = str(Path(__file__).resolve().parents[3])
    env = os.environ.copy()
    existing = env.get("PYTHONPATH")
    env["PYTHONPATH"] = f"{python_root}{os.pathsep}{existing}" if existing else python_root
    return env


def test_python_m_cactus_convert_runs_cli() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "cactus.convert", "--help"],
        env=_env_with_python_root(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "usage: python -m cactus.convert" in proc.stdout
    assert "{convert,qdq,validate}" in proc.stdout


def test_python_m_cactus_convert_cli_runs_cli() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "cactus.convert.cli", "--help"],
        env=_env_with_python_root(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "usage: python -m cactus.convert" in proc.stdout
