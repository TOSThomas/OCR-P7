
import requests
import pandas as pd

from datetime import datetime, timedelta, timezone


# ============================================================
# CONFIGURATION
# ============================================================

API_URL = (
    "https://public.opendatasoft.com/api/explore/v2.1/"
    "catalog/datasets/evenements-publics-openagenda/exports/json"
)

VILLE = "Paris"

DATE_MIN = (
    datetime.now(timezone.utc) - timedelta(days=365)
).strftime("%Y-%m-%d")


# ============================================================
# RECUPERATION DES EVENEMENTS
# ============================================================

def recuperer_agenda():

    params = {
        "where": (
            f'location_city = "{VILLE}" '
            f'AND lastdate_begin >= "{DATE_MIN}"'
        ),
        "timezone": "Europe/Paris"
    }

    print("Récupération des événements OpenAgenda...")
    print(f"Ville : {VILLE}")
    print(f"Date minimale : {DATE_MIN}")

    response = requests.get(
        API_URL,
        params=params,
        timeout=600
    )

    response.raise_for_status()

    events = response.json()

    if isinstance(events, dict):
        events = events.get("results", [])

    if not events:
        print("Aucun événement récupéré.")
        return pd.DataFrame()

    df = pd.json_normalize(events)

    print(f"Événements récupérés : {len(df)}")

    return df


# ============================================================
# ANALYSE DES DONNEES
# ============================================================

def analyser_df(df):

    if df.empty:
        print("Le DataFrame est vide.")
        return

    print("\nInformations générales :")
    df.info()

    print("\nNombre de valeurs manquantes :")
    print(df.isna().sum().sort_values(ascending=False))

    print("\nExemples d'événements :")
    print(df[["title_fr", "location_city"]].head())

    if "uid" in df.columns:
        print(
            "\nNombre de doublons :",
            df["uid"].duplicated().sum()
        )


# ============================================================
# NETTOYAGE DES DONNEES
# ============================================================

def nettoyer_df(df):

    if df.empty:
        return df.copy()

    df = df.copy()

    # --------------------------------------------------------
    # 1. Vérification du champ de localisation
    # --------------------------------------------------------

    if "location_city" not in df.columns:
        raise ValueError(
            "La colonne location_city est absente. "
            "Impossible de garantir que les données concernent Paris."
        )

    # --------------------------------------------------------
    # 2. Conservation de Paris uniquement
    # --------------------------------------------------------

    df = df[
        df["location_city"]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.casefold()
        == VILLE.casefold()
    ].copy()

    print(f"Événements situés à Paris : {len(df)}")

    if df.empty:
        print("Aucun événement parisien conservé.")
        return df

    # --------------------------------------------------------
    # 3. Suppression des colonnes inutiles
    # --------------------------------------------------------

    columns_to_drop = [
        "contributor_email",
        "contributor_contactnumber",
        "contributor_contactname",
        "contributor_contactposition",
        "contributor_organization",
        "imagecredits",
        "location_imagecredits",
        "location_phone",
        "location_links",
        "location_tags",
        "links",
    ]

    df = df.drop(
        columns=columns_to_drop,
        errors="ignore"
    )

    # --------------------------------------------------------
    # 4. Suppression des événements sans titre
    # --------------------------------------------------------

    if "title_fr" not in df.columns:
        raise ValueError("La colonne title_fr est absente.")

    df = df.dropna(subset=["title_fr"])

    df = df[
        df["title_fr"].astype(str).str.strip() != ""
    ].copy()

    # --------------------------------------------------------
    # 5. Suppression des doublons
    # --------------------------------------------------------

    if "uid" in df.columns:
        df = df.drop_duplicates(
            subset=["uid"],
            keep="last"
        )

    # --------------------------------------------------------
    # 6. Conversion des âges
    # --------------------------------------------------------

    for col in ["age_min", "age_max"]:

        if col in df.columns:
            df[col] = pd.to_numeric(
                df[col],
                errors="coerce"
            ).astype("Int64")

    # --------------------------------------------------------
    # 7. Conversion des dates
    # --------------------------------------------------------

    date_columns = [
        "firstdate_begin",
        "firstdate_end",
        "lastdate_begin",
        "lastdate_end",
        "updatedat",
    ]

    for col in date_columns:

        if col in df.columns:
            df[col] = pd.to_datetime(
                df[col],
                errors="coerce",
                utc=True
            )

    # --------------------------------------------------------
    # 8. Création des colonnes standardisées
    # --------------------------------------------------------

    if "firstdate_begin" in df.columns:
        df["date_start"] = df["firstdate_begin"]

    if "lastdate_end" in df.columns:
        df["date_end"] = df["lastdate_end"]

    # Création d'une localisation complète
    location_columns = [
        "location_name",
        "location_address",
        "location_postalcode",
        "location_city",
    ]

    available_columns = [
        col for col in location_columns
        if col in df.columns
    ]

    if available_columns:

        df["location"] = (
            df[available_columns]
            .fillna("")
            .astype(str)
            .agg(", ".join, axis=1)
        )

        df["location"] = (
            df["location"]
            .str.replace(r"(,\s*)+", ", ", regex=True)
            .str.strip(" ,")
        )

    # Standardisation du titre et de la description
    df["title"] = df["title_fr"]

    if "description_fr" in df.columns:
        df["description"] = df["description_fr"]

    print("\nNettoyage terminé.")
    print(f"Événements conservés : {len(df)}")

    return df
