"""Tests for the flopy-surrogate CLI."""

from __future__ import annotations

import json
import subprocess
import sys

import pytest

from flopy_surrogate.cli import _parse_grid, build_parser, main


class TestParser:
    def test_info_command(self) -> None:
        parser = build_parser()
        args = parser.parse_args(["info"])
        assert args.command == "info"

    def test_train_defaults(self) -> None:
        parser = build_parser()
        args = parser.parse_args(["train"])
        assert args.grid == "10x10"
        assert args.arch == "auto"
        assert args.epochs == 50

    def test_run_requires_model(self) -> None:
        parser = build_parser()
        with pytest.raises(SystemExit):
            parser.parse_args(["run"])

    def test_version_flag(self, capsys: pytest.CaptureFixture[str]) -> None:
        with pytest.raises(SystemExit) as exc_info:
            main(["--version"])
        assert exc_info.value.code == 0
        captured = capsys.readouterr()
        assert "flopy-surrogate" in captured.out


class TestGridParsing:
    def test_square(self) -> None:
        assert _parse_grid("10") == (10, 10)

    def test_rect(self) -> None:
        assert _parse_grid("20x30") == (20, 30)

    def test_invalid(self) -> None:
        with pytest.raises(ValueError):
            _parse_grid("a")


class TestInfoCommand:
    def test_info_output(self, capsys: pytest.CaptureFixture[str]) -> None:
        rc = main(["info"])
        assert rc == 0
        captured = capsys.readouterr()
        data = json.loads(captured.out)
        assert "version" in data
        assert "architectures" in data
        assert "FNOHeadPredictor" in data["architectures"]
        assert "EnsembleSurrogate" in data["architectures"]


class TestTrainCommand:
    def test_train_small(self, tmp_path, capsys: pytest.CaptureFixture[str]) -> None:
        out = str(tmp_path / "model.pt")
        rc = main([
            "train",
            "--grid", "5x5",
            "--arch", "mlp",
            "--n-samples", "8",
            "--epochs", "2",
            "--out", out,
        ])
        assert rc == 0
        assert (tmp_path / "model.pt").exists()


class TestRunCommand:
    def test_run_with_model(self, tmp_path, capsys: pytest.CaptureFixture[str]) -> None:
        # First train a tiny model
        model_path = str(tmp_path / "m.pt")
        main([
            "train",
            "--grid", "5x5",
            "--arch", "mlp",
            "--n-samples", "8",
            "--epochs", "2",
            "--out", model_path,
        ])
        # Then run it
        rc = main([
            "run",
            "--model", model_path,
            "--steps", "10",
            "--rebase", "adaptive",
            "--threshold", "10.0",
            "--max-interval", "100",
        ])
        assert rc == 0


class TestSubprocessEntry:
    def test_flopy_surrogate_info(self) -> None:
        result = subprocess.run(
            [sys.executable, "-m", "flopy_surrogate.cli", "info"],
            capture_output=True, text=True, timeout=30,
        )
        assert result.returncode == 0
        data = json.loads(result.stdout)
        assert "version" in data
