"""Tests for :mod:`modules.data_loader`.

These tests exercise the loader against every supported file format using
small in-memory fixtures written to a temporary directory. No domain-specific
column names are assumed; the loader must work for arbitrary schemas.
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import pandas as pd
import pytest

from modules.data_loader import DataLoader, DataLoadError


@pytest.fixture()
def loader() -> DataLoader:
    return DataLoader()


def test_load_csv(loader: DataLoader, tmp_path: Path) -> None:
    path = tmp_path / "data.csv"
    path.write_text("a,b,c\n1,2,3\n4,5,6\n", encoding="utf-8")

    df = loader.load(str(path))

    assert isinstance(df, pd.DataFrame)
    assert df.shape == (2, 3)
    assert list(df.columns) == ["a", "b", "c"]


def test_load_tsv(loader: DataLoader, tmp_path: Path) -> None:
    path = tmp_path / "data.tsv"
    path.write_text("x\ty\n10\t20\n30\t40\n", encoding="utf-8")

    df = loader.load(str(path))

    assert df.shape == (2, 2)
    assert list(df.columns) == ["x", "y"]


def test_load_json_records(loader: DataLoader, tmp_path: Path) -> None:
    path = tmp_path / "data.json"
    records = [{"k": 1, "v": "a"}, {"k": 2, "v": "b"}]
    path.write_text(json.dumps(records), encoding="utf-8")

    df = loader.load(str(path))

    assert df.shape == (2, 2)
    assert set(df.columns) == {"k", "v"}


def test_load_json_nested_records(loader: DataLoader, tmp_path: Path) -> None:
    path = tmp_path / "nested.json"
    records = [
        {"k": 1, "v": "a", "extra": {"ignored": True}},
        {"k": 2, "v": "b", "extra": {"ignored": False}},
        {"k": 3, "v": "c", "extra": {"ignored": True}},
    ]
    path.write_text(json.dumps(records), encoding="utf-8")

    df = loader.load(str(path))

    assert df.shape[0] == 3
    assert "k" in df.columns


def test_load_xlsx(loader: DataLoader, tmp_path: Path) -> None:
    openpyxl = pytest.importorskip("openpyxl")
    path = tmp_path / "data.xlsx"
    pd.DataFrame({"p": [1, 2], "q": [3, 4]}).to_excel(path, index=False)

    df = loader.load(str(path))

    assert df.shape == (2, 2)
    assert set(df.columns) == {"p", "q"}


def test_load_from_bytes_with_filename(loader: DataLoader) -> None:
    payload = b"col1,col2\n7,8\n9,10\n"
    df = loader.load(payload, filename="upload.csv")

    assert df.shape == (2, 2)
    assert list(df.columns) == ["col1", "col2"]


def test_load_from_file_like_object(loader: DataLoader) -> None:
    buffer = io.BytesIO(b"m,n\n1,2\n")
    buffer.name = "stream.csv"  # type: ignore[attr-defined]

    df = loader.load(buffer)

    assert df.shape == (1, 2)


def test_unsupported_extension_raises(loader: DataLoader, tmp_path: Path) -> None:
    path = tmp_path / "data.unknown"
    path.write_text("nonsense", encoding="utf-8")

    with pytest.raises(DataLoadError):
        loader.load(str(path))


def test_missing_file_raises(loader: DataLoader, tmp_path: Path) -> None:
    with pytest.raises(DataLoadError):
        loader.load(str(tmp_path / "does_not_exist.csv"))


def test_bytes_without_filename_raises(loader: DataLoader) -> None:
    with pytest.raises(DataLoadError):
        loader.load(b"a,b\n1,2\n")
