
import numpy as np
import pytest

from unittest.mock import patch, MagicMock

from scripts.embedding import generate_embeddings


def test_generate_embeddings():
    fake_embeddings = np.array([
        [0.6, 0.8],
        [0.8, 0.6],
    ], dtype=np.float32)

    with patch("scripts.embedding.model.encode") as mock_encode:
        mock_encode.return_value = fake_embeddings

        result = generate_embeddings(
            ["Concert classique", "Festival musical"]
        )

    assert isinstance(result, np.ndarray)
    assert result.shape == (2, 2)
    assert result.dtype == np.float32

    mock_encode.assert_called_once_with(
        ["Concert classique", "Festival musical"],
        batch_size=32,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True
    )


def test_generate_embeddings_custom_batch_size():
    fake_embeddings = np.array([[1.0, 0.0]], dtype=np.float32)

    with patch("scripts.embedding.model.encode") as mock_encode:
        mock_encode.return_value = fake_embeddings

        generate_embeddings(
            ["Concert classique"],
            batch_size=16
        )

    assert mock_encode.call_args.kwargs["batch_size"] == 16


def test_generate_embeddings_empty_list():
    with patch("scripts.embedding.model.encode") as mock_encode:
        mock_encode.return_value = np.empty((0, 384))

        result = generate_embeddings([])

    assert isinstance(result, np.ndarray)
    assert result.shape == (0, 384)
