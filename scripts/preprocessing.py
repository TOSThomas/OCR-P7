
import requests
import pandas as pd
from datetime import datetime, timedelta

VILLE = "Paris"
DATE = (datetime.now() - timedelta(days=365)).strftime("%Y-%m-%d")

API_URL = (
    "https://public.opendatasoft.com/api/explore/v2.1/"
    "catalog/datasets/evenements-publics-openagenda/exports/json"
)

def recuperer_agenda():

    params = {
        "where": (
            f'location_city = "{VILLE}" '
            f'AND firstdate_begin >= "{DATE}"'
        ),
        "limit": -1
    }

    response = requests.get(
        API_URL,
        params=params,
        timeout=600
    )

    response.raise_for_status()
    events = response.json()
    df = pd.json_normalize(events)

    print(f"{len(df)} events")
    return df


def analyser_df(df_events):
    print(df_events.info())

    print("\n==== Liste des colonnes avec la même valeur ====")
    for col in df_events.columns:
        if df_events[col].nunique() <= 1:
            print(col)

    print("\n==== Liste des colonnes NaN ====")
    nan_percent = (df_events.isna().mean() * 100).sort_values(ascending=False)
    print(nan_percent)

    print("\n==== Analyse du head ====")
    for col in df_events.columns:
        print(f"\n--- {col} ---")
        print(df_events[col].head().to_string(index=False))

    print("\n==== Vérifier qu'on a aucun doublon ====")
    if df_events["uid"].nunique(dropna=False) == len(df_events):
        print("Aucun doublon")
    else:
        print("Doublons présents")


def nettoyer_df(df_events):
    df_events = df_events.drop(columns=[
        # Les colonnes inutiles ou constantes
        "contributor_email",
        "contributor_contactnumber",
        "contributor_contactname",
        "contributor_contactposition",
        "contributor_organization",
        "imagecredits",
        "thumbnail",
        "originalimage",
        "location_image",
        "location_imagecredits",
        "location_phone",
        "location_website",
        "location_links",
        "location_tags",
        "links",
        "category",

        # Trop de NaN
        "onlineaccesslink",
        "location_access_fr",
    ], errors="ignore")

    df_events = df_events.dropna(subset=["title_fr"])

    # Je passe en int les ages
    df_events["age_min"] = df_events["age_min"].astype("Int8")
    df_events["age_max"] = df_events["age_max"].astype("Int8")

    # Je convertis les colonnes de date en date pd
    dates = [
        "firstdate_begin",
        "firstdate_end",
        "lastdate_begin",
        "lastdate_end"
    ]
    for col in dates:
        df_events[col] = pd.to_datetime(df_events[col], errors="coerce", utc=True)

    return df_events