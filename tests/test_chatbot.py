from unittest.mock import MagicMock
import pytest
from scripts import chatbot as chatbot_module


def test_retrieve_events(monkeypatch):
    events = [
        {
            "uid": "event-1",
            "title": "Concert classique",
            "date_end": "2099-06-15T20:00:00+00:00",
        },
        {
            "uid": "event-1",
            "title": "Concert classique",
            "date_end": "2099-06-15T20:00:00+00:00",
        },
        {
            "uid": "event-2",
            "title": "Ancien concert",
            "date_end": "2020-01-01T20:00:00+00:00",
        },
    ]

    monkeypatch.setattr(
        chatbot_module,
        "search_events",
        lambda *args, **kwargs: events
    )

    results = chatbot_module.retrieve_events(
        "concert",
        top_k=5
    )

    assert len(results) == 1
    assert results[0]["uid"] == "event-1"


def test_retrieve_events_without_date(monkeypatch):
    events = [
        {
            "uid": "event-1",
            "title": "Concert classique",
        }
    ]

    monkeypatch.setattr(
        chatbot_module,
        "search_events",
        lambda *args, **kwargs: events
    )

    results = chatbot_module.retrieve_events("concert")

    assert results == []


def test_format_date():
    result = chatbot_module.format_date(
        "2026-06-15T12:00:00+00:00"
    )

    assert "15/06/2026" in result


def test_format_date_invalid():
    result = chatbot_module.format_date("date invalide")

    assert result == "Non renseignée"


def test_format_context():
    events = [
        {
            "title": "Concert classique",
            "description": "Un concert de musique classique.",
            "location": "Salle Pleyel, Paris",
            "date_start": "2026-06-15T12:00:00+00:00",
            "date_end": "2026-06-15T20:00:00+00:00",
            "conditions_fr": "Gratuit",
            "canonicalurl": "https://example.com/concert",
        }
    ]

    context = chatbot_module.format_context(events)

    assert "Concert classique" in context
    assert "Salle Pleyel" in context
    assert "Gratuit" in context
    assert "https://example.com/concert" in context


def test_format_context_empty():
    context = chatbot_module.format_context([])

    assert context == "Aucun événement"


def test_chatbot_empty_question():
    with pytest.raises(ValueError):
        chatbot_module.chatbot("")


def test_chatbot(monkeypatch):
    events = [
        {
            "uid": "event-1",
            "title": "Concert classique",
        }
    ]

    fake_chain = MagicMock()
    fake_chain.invoke.return_value = "Voici un concert à Paris."

    monkeypatch.setattr(
        chatbot_module,
        "retrieve_events",
        lambda *args, **kwargs: events
    )

    monkeypatch.setattr(
        chatbot_module,
        "rag_chain",
        fake_chain
    )

    response, returned_events = chatbot_module.chatbot(
        "Je cherche un concert."
    )

    assert response == "Voici un concert à Paris."
    assert returned_events == events

    fake_chain.invoke.assert_called_once()


def test_chatbot_unsupported_city(monkeypatch):

    def unexpected_retrieval(*args, **kwargs):
        pytest.fail("La recherche FAISS ne devrait pas être exécutée")

    monkeypatch.setattr(chatbot_module, "retrieve_events", unexpected_retrieval)
    response, events = chatbot_module.chatbot("Je cherche des événements à Versailles.")

    assert "Versailles" in response
    assert "n'est pas couverte" in response
    assert events == []