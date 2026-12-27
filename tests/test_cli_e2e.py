"""End-to-end CLI integration tests.

Verifies the CLI entry point, subcommands, and checkpoint roundtrip
without requiring a MODFLOW binary.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import torch

PYTHON = sys.executable


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    """Run the CLI as a subprocess and return the result."""
    return subprocess.run(
        [PYTHON, "-m", "flopy_surrogate", *args],
        capture_output=True,
        text=True,
        timeout=60,
    )


class TestCLIEntry:
    def test_help_flag(self) -> None:
        """`python -m flopy_surrogate --help` exits 0 and shows subcommands."""
        result = _run_cli("--help")
        assert result.returncode == 0
        assert "info" in result.stdout
        assert "train" in result.stdout
        assert "run" in result.stdout

    def test_info_command(self) -> None:
        """`info` returns valid JSON with architecture names."""
        result = _run_cli("info")
        assert result.returncode == 0
        data = json.loads(result.stdout)
        assert "version" in data
        assert "architectures" in data
        archs = data["architectures"]
        assert any("MLP" in a for a in archs)
        assert any("FNO" in a for a in archs)
        assert any("CNN" in a for a in archs)

    def test_train_help_flags(self) -> None:
        """`train --help` lists all expected flags."""
        result = _run_cli("train", "--help")
        assert result.returncode == 0
        expected_flags = [
            "--grid",
            "--arch",
            "--n-samples",
            "--epochs",
            "--lr",
            "--batch-size",
            "--seed",
            "--out",
        ]
        for flag in expected_flags:
            assert flag in result.stdout, f"Missing flag: {flag}"

    def test_version_flag(self) -> None:
        """`--version` prints the package version."""
        result = _run_cli("--version")
        assert result.returncode == 0
        import flopy_surrogate
        assert flopy_surrogate.__version__ in result.stdout


class TestCheckpointRoundtrip:
    def test_train_and_load_checkpoint(self, tmp_path: Path) -> None:
        """Train a tiny FNO via CLI and verify checkpoint structure."""
        out_path = tmp_path / "fno_model.pt"

        result = _run_cli(
            "train",
            "--grid", "4x4",
            "--arch", "fno",
            "--n-samples", "8",
            "--epochs", "1",
            "--batch-size", "4",
            "--seed", "42",
            "--out", str(out_path),
        )
        assert result.returncode == 0, f"train failed: {result.stderr}"
        assert out_path.exists()

        ckpt = torch.load(out_path, map_location="cpu", weights_only=False)
        assert ckpt["arch"] == "FNOHeadPredictor"
        assert ckpt["nrow"] == 4
        assert ckpt["ncol"] == 4
        assert ckpt["in_dim"] == 16
        assert ckpt["out_dim"] == 16
        assert "model_state" in ckpt
        assert "schema_version" in ckpt
        import flopy_surrogate
        assert ckpt["version"] == flopy_surrogate.__version__
