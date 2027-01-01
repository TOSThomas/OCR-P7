import pandas as pd
import pytest
from scripts.preprocessing import (recuperer_agenda, nettoyer_df, API_URL)


def test_recuperer_agenda():

    class FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return [
                {
                    "uid": "event-1",
                    "title_fr": "Concert classique",
                    "location_city": "Paris",
                }
            ]

    def fake_get(url, params, timeout):
        assert url == API_URL
        assert "Paris" in params["where"]
        assert params["timezone"] == "Europe/Paris"
        assert timeout == 600
        return FakeResponse()

    import scripts.preprocessing as preprocessing

    original_get = preprocessing.requests.get
    preprocessing.requests.get = fake_get

    try:
        df = recuperer_agenda()
    finally:
        preprocessing.requests.get = original_get

    assert len(df) == 1
    assert df.iloc[0]["title_fr"] == "Concert classique"


def test_recuperer_agenda_vide(monkeypatch):

    class FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return []

    monkeypatch.setattr(
        "scripts.preprocessing.requests.get",
        lambda *args, **kwargs: FakeResponse()
    )

    df = recuperer_agenda()

    assert isinstance(df, pd.DataFrame)
    assert df.empty


def test_recuperer_agenda_erreur_api(monkeypatch):

    def fake_get(*args, **kwargs):
        raise RuntimeError("Erreur API")

    monkeypatch.setattr(
        "scripts.preprocessing.requests.get",
        fake_get
    )

    with pytest.raises(RuntimeError, match="Erreur API"):
        recuperer_agenda()


def test_nettoyer_df():

    df = pd.DataFrame([
        {
            "uid": "event-1",
            "title_fr": "Concert classique",
            "description_fr": "Un concert à Paris",
            "location_city": "Paris",
            "firstdate_begin": "2027-01-15T18:00:00Z",
            "lastdate_end": "2027-01-15T20:00:00Z",
            "age_min": "12",
        },
        {
            "uid": "event-1",
            "title_fr": "Concert classique actualisé",
            "description_fr": "Description actualisée",
            "location_city": "Paris",
            "firstdate_begin": "2027-01-15T18:00:00Z",
            "lastdate_end": "2027-01-15T20:00:00Z",
            "age_min": "12",
        },
        {
            "uid": "event-2",
            "title_fr": "Exposition à Versailles",
            "description_fr": "Une exposition",
            "location_city": "Versailles",
        },
        {
            "uid": "event-3",
            "title_fr": "   ",
            "description_fr": "Sans titre",
            "location_city": "Paris",
        },
    ])

    result = nettoyer_df(df)

    assert len(result) == 1
    assert result.iloc[0]["uid"] == "event-1"
    assert result.iloc[0]["title"] == "Concert classique actualisé"
    assert result.iloc[0]["location_city"] == "Paris"

    assert pd.api.types.is_datetime64_any_dtype(
        result["date_start"]
    )

    assert result.iloc[0]["age_min"] == 12


def test_nettoyer_df_sans_colonne_ville():

    df = pd.DataFrame([
        {"uid": "event-1", "title_fr": "Concert"}
    ])

    with pytest.raises(ValueError, match="location_city"):
        nettoyer_df(df)


def test_nettoyer_df_sans_colonne_titre():

    df = pd.DataFrame([
        {"uid": "event-1", "location_city": "Paris"}
    ])

    with pytest.raises(ValueError, match="title_fr"):
        nettoyer_df(df)


def test_nettoyer_df_vide():
    df = pd.DataFrame()
    result = nettoyer_df(df)
    assert result.empty