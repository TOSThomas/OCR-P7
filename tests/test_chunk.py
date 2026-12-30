
import pandas as pd
import pytest

from scripts.chunk import split_text, create_chunks


def test_split_text():
    text = "A" * 1200

    chunks = split_text(text, chunk_size=500, overlap=100)

    assert len(chunks) == 3
    assert len(chunks[0]) == 500
    assert len(chunks[1]) == 500
    assert len(chunks[2]) == 400


def test_split_text_empty():
    assert split_text("") == []
    assert split_text(None) == []


def test_split_text_overlap():
    text = "A" * 1000

    chunks = split_text(text, chunk_size=500, overlap=100)

    assert chunks[0][-100:] == chunks[1][:100]


def test_create_chunks():
    df = pd.DataFrame([
        {
            "uid": "event-1",
            "title": "Concert classique",
            "description": "Un concert de musique classique.",
            "location_city": "Paris",
            "location_name": "Salle Pleyel",
            "location_address": "252 rue du Faubourg Saint-Honoré",
            "canonicalurl": "https://example.com/event-1",
        },
        {
            "uid": "event-2",
            "title": "Festival",
            "description": "Un festival musical.",
            "location_city": "Versailles",
            "location_name": "Château",
        },
    ])

    chunks = create_chunks(df)

    assert len(chunks) >= 1
    assert all(chunks["uid"] == "event-1")
    assert all(chunks["location_city"] == "Paris")
    assert "Concert classique" in chunks.iloc[0]["text"]


def test_create_chunks_empty():
    df = pd.DataFrame()

    chunks = create_chunks(df)

    assert chunks.empty


def test_create_chunks_without_paris_events():
    df = pd.DataFrame([
        {
            "uid": "event-1",
            "title": "Concert",
            "description": "Un concert.",
            "location_city": "Versailles",
        }
    ])

    chunks = create_chunks(df)

    assert chunks.empty


def test_create_chunks_missing_description():
    df = pd.DataFrame([
        {
            "uid": "event-1",
            "title": "Concert",
            "description": "",
            "location_city": "Paris",
        }
    ])

    chunks = create_chunks(df)

    assert not chunks.empty
    assert "Concert" in chunks.iloc[0]["text"]
