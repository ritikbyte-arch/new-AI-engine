"""A second copy of this folder must not replace the key HIS already signs with."""

from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from scripts import dev_keys


def test_an_existing_private_key_is_kept(monkeypatch: pytest.MonkeyPatch) -> None:
    with TemporaryDirectory() as folder:
        tmp_path = Path(folder)
        monkeypatch.setattr(dev_keys, "PRIVATE", tmp_path / "home" / "private.pem")
        monkeypatch.setattr(dev_keys, "PUBLIC", tmp_path / "first" / "public.pem")
        dev_keys.main()
        private, public = dev_keys.PRIVATE.read_bytes(), dev_keys.PUBLIC.read_bytes()
        monkeypatch.setattr(dev_keys, "PUBLIC", tmp_path / "second" / "public.pem")
        dev_keys.main()
        assert dev_keys.PRIVATE.read_bytes() == private
        assert dev_keys.PUBLIC.read_bytes() == public
