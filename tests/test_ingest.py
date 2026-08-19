import pytest

from src.ingest import chunk_text


def test_chunk_text_basic():
    text = "a" * 1000
    chunks = chunk_text(text, chunk_size=300, overlap=50)
    assert len(chunks) > 1
    assert all(len(c) <= 300 for c in chunks)


def test_chunk_text_short_input():
    text = "short text"
    chunks = chunk_text(text, chunk_size=800, overlap=100)
    assert chunks == ["short text"]


def test_chunk_text_empty_input():
    assert chunk_text("", chunk_size=800, overlap=100) == []


def test_chunk_text_rejects_bad_overlap():
    with pytest.raises(ValueError):
        chunk_text("some text", chunk_size=100, overlap=100)
