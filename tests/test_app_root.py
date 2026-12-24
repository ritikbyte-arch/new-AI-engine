"""Where the server keeps its files: the repository folder normally, the folder of the .exe when it is a built program."""

import sys
from pathlib import Path

import pytest

from app.core import settings as cfg


def test_from_source_the_root_is_the_repository_folder() -> None:
    assert cfg.app_root() == Path(cfg.__file__).resolve().parents[2]
    assert (cfg.app_root() / "pyproject.toml").exists()


def test_a_built_program_keeps_its_files_next_to_the_exe_not_in_its_temporary_unpack_folder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    exe = Path.home() / "his-ai-test" / "his-ai.exe"  # never created: only the path is used
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(exe))
    assert cfg.app_root() == exe.parent.resolve()
