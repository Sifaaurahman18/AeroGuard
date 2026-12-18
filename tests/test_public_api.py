from pathlib import Path

import pytest

import aeroguard
from aeroguard.data.download import EXPECTED_FILES, download_cmapss


def test_samples_ship_with_the_package() -> None:
    for name in aeroguard.SAMPLES:
        assert aeroguard.load_sample(name).shape[1] == 26
    with pytest.raises(ValueError, match="unknown sample"):
        aeroguard.load_sample("nope")


def test_read_file_accepts_csv(tmp_path: Path) -> None:
    path = tmp_path / "engines.csv"
    aeroguard.load_sample("fd001").to_csv(path, index=False)
    assert len(aeroguard.read_file(path)) == len(aeroguard.load_sample("fd001"))


def test_download_reuses_existing_files(tmp_path: Path, monkeypatch) -> None:
    target = tmp_path / "CMAPSSData"
    target.mkdir()
    for name in EXPECTED_FILES:
        (target / name).write_text("1 1\n")

    def no_network(*args, **kwargs):
        raise AssertionError("must not download when the files exist")

    monkeypatch.setattr("aeroguard.data.download._resume", no_network)
    assert download_cmapss(tmp_path) == target
