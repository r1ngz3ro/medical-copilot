"""The shipped snapshot: index restored on first use, RCP dataset read gzipped."""

from __future__ import annotations

import gzip
import json
import tarfile
from dataclasses import replace

import pytest

import core.snapshot as snapshot
from core.config import settings
from core.providers import resolve
from core.pharmacy.rcp_store import load_entries


@pytest.fixture
def archive(tmp_path, monkeypatch):
    src = tmp_path / "src" / "chroma"
    src.mkdir(parents=True)
    (src / "chroma.sqlite3").write_text("db")
    path = tmp_path / "chroma.tgz"
    with tarfile.open(path, "w:gz") as tar:
        tar.add(src, arcname="chroma")
    monkeypatch.setattr(snapshot, "CHROMA_ARCHIVE", path)
    return path


def _settings(tmp_path, model="bge-m3"):
    return replace(
        settings,
        chat=resolve("ollama"),
        embed=replace(resolve("ollama"), embed_model=model),
        processed_dir=tmp_path / "processed_ollama",
    )


def test_restores_once_into_an_empty_data_dir(tmp_path, archive):
    s = _settings(tmp_path)
    assert snapshot.restore_index(s) is True
    assert (s.processed_dir / "chroma" / "chroma.sqlite3").read_text() == "db"
    assert snapshot.restore_index(s) is False  # an index exists: left alone


def test_other_embedding_model_is_not_restored(tmp_path, archive):
    s = _settings(tmp_path, model="nomic-embed-text")
    assert snapshot.restore_index(s) is False
    assert not snapshot.has_index(s)


def test_rcp_dataset_read_gzipped(tmp_path):
    path = tmp_path / "rcp.json.gz"
    entries = [{"name": "MOPRAL", "keys": ["omeprazole"]}]
    path.write_bytes(gzip.compress(json.dumps({"entries": entries}).encode()))
    assert load_entries(path) == entries
