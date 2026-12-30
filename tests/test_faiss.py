
import numpy as np
import pandas as pd
import pytest

from scripts.faiss import (
    create_faiss_index,
    load_faiss_index,
    search_events,
)


class FakeModel:
    def encode(self, texts, **kwargs):
        return np.array([[1.0, 0.0, 0.0]], dtype=np.float32)


@pytest.fixture
def sample_data():
    embeddings = np.array([
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float32)

    chunks = pd.DataFrame([
        {"uid": "event-1", "title": "Concert classique"},
        {"uid": "event-2", "title": "Festival musical"},
        {"uid": "event-3", "title": "Exposition artistique"},
    ])

    return embeddings, chunks


def test_create_faiss_index(tmp_path, sample_data):
    embeddings, chunks = sample_data

    index = create_faiss_index(
        embeddings,
        chunks,
        output_dir=str(tmp_path)
    )

    assert index.ntotal == 3
    assert (tmp_path / "events.index").exists()
    assert (tmp_path / "events_metadata.json").exists()


def test_create_faiss_index_empty(tmp_path):
    with pytest.raises(ValueError):
        create_faiss_index(
            np.empty((0, 3)),
            pd.DataFrame(),
            output_dir=str(tmp_path)
        )


def test_create_faiss_index_mismatched_data(tmp_path, sample_data):
    embeddings, chunks = sample_data

    with pytest.raises(ValueError):
        create_faiss_index(
            embeddings[:2],
            chunks,
            output_dir=str(tmp_path)
        )


def test_load_faiss_index(tmp_path, sample_data):
    embeddings, chunks = sample_data

    create_faiss_index(
        embeddings,
        chunks,
        output_dir=str(tmp_path)
    )

    index, metadata = load_faiss_index(
        str(tmp_path / "events.index"),
        str(tmp_path / "events_metadata.json")
    )

    assert index.ntotal == 3
    assert len(metadata) == 3
    assert metadata[0]["title"] == "Concert classique"


def test_search_events(sample_data):
    embeddings, chunks = sample_data

    index = create_faiss_index(
        embeddings,
        chunks,
        output_dir="models/test_faiss"
    )

    metadata = chunks.to_dict(orient="records")

    results = search_events(
        "concert classique",
        FakeModel(),
        index,
        metadata,
        top_k=2
    )

    assert len(results) == 2
    assert results[0]["title"] == "Concert classique"
    assert results[0]["similarity"] == pytest.approx(1.0)


def test_search_events_empty_question(sample_data):
    embeddings, chunks = sample_data

    index = create_faiss_index(
        embeddings,
        chunks,
        output_dir="models/test_faiss"
    )

    metadata = chunks.to_dict(orient="records")

    with pytest.raises(ValueError):
        search_events("", FakeModel(), index, metadata)


def test_search_events_invalid_top_k(sample_data):
    embeddings, chunks = sample_data

    index = create_faiss_index(
        embeddings,
        chunks,
        output_dir="models/test_faiss"
    )

    metadata = chunks.to_dict(orient="records")

    with pytest.raises(ValueError):
        search_events(
            "concert",
            FakeModel(),
            index,
            metadata,
            top_k=0
        )
