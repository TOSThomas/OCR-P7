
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

REGION = "Île-de-France"

# On récupère les événements dont la dernière occurrence
# commence au moins 365 jours avant la date actuelle.
DATE_MIN = (
    datetime.now(timezone.utc) - timedelta(days=365)
).strftime("%Y-%m-%d")


# ============================================================
# RECUPERATION DES EVENEMENTS
# ============================================================

def recuperer_agenda():

    params = {
        "where": (
            f'location_region = "{REGION}" '
            f'AND lastdate_begin >= "{DATE_MIN}"'
        ),
        "timezone": "Europe/Paris"
    }

    print("Récupération des événements OpenAgenda...")
    print(f"Région : {REGION}")
    print(f"Date minimale : {DATE_MIN}")

    response = requests.get(
        API_URL,
        params=params,
        timeout=600
    )

    response.raise_for_status()

    events = response.json()

    # Vérification du format de la réponse
    if isinstance(events, dict):
        events = events.get("results", [])

    if not events:
        print("Aucun événement récupéré.")
        return pd.DataFrame()

    df = pd.json_normalize(events)

    print(f"\nNombre d'événements récupérés : {len(df)}")

    return df


# ============================================================
# ANALYSE DU DATAFRAME
# ============================================================

def analyser_df(df_events):

    if df_events.empty:
        print("Le DataFrame est vide.")
        return

    print("\n==== INFORMATIONS GENERALES ====")
    df_events.info()

    print("\n==== COLONNES CONSTANTES ====")

    for col in df_events.columns:
        if df_events[col].nunique(dropna=False) <= 1:
            print(col)

    print("\n==== POURCENTAGE DE VALEURS MANQUANTES ====")

    nan_percent = (
        df_events.isna()
        .mean()
        .mul(100)
        .sort_values(ascending=False)
    )

    print(nan_percent)

    print("\n==== EXEMPLES DE VALEURS ====")

    for col in df_events.columns:

        print(f"\n--- {col} ---")

        print(
            df_events[col]
            .head()
            .to_string(index=False)
        )

    print("\n==== VERIFICATION DES DOUBLONS ====")

    if "uid" in df_events.columns:

        duplicates = df_events["uid"].duplicated().sum()

        print(f"Nombre de doublons : {duplicates}")

    else:
        print("Colonne uid absente.")


# ============================================================
# NETTOYAGE DES DONNEES
# ============================================================

def nettoyer_df(df_events):

    if df_events.empty:
        return df_events.copy()

    df_events = df_events.copy()

    # --------------------------------------------------------
    # 1. Suppression des colonnes inutiles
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

    df_events = df_events.drop(
        columns=columns_to_drop,
        errors="ignore"
    )

    # --------------------------------------------------------
    # 2. Suppression des événements sans titre
    # --------------------------------------------------------

    if "title_fr" in df_events.columns:

        df_events = df_events.dropna(
            subset=["title_fr"]
        )

        df_events = df_events[
            df_events["title_fr"].astype(str).str.strip() != ""
        ]

    # --------------------------------------------------------
    # 3. Suppression des doublons
    # --------------------------------------------------------

    if "uid" in df_events.columns:

        df_events = df_events.drop_duplicates(
            subset=["uid"],
            keep="last"
        )

    # --------------------------------------------------------
    # 4. Conversion des âges
    # --------------------------------------------------------

    for col in ["age_min", "age_max"]:

        if col in df_events.columns:

            df_events[col] = pd.to_numeric(
                df_events[col],
                errors="coerce"
            ).astype("Int64")

    # --------------------------------------------------------
    # 5. Conversion des dates
    # --------------------------------------------------------

    date_columns = [
        "firstdate_begin",
        "firstdate_end",
        "lastdate_begin",
        "lastdate_end",
        "updatedat",
    ]

    for col in date_columns:

        if col in df_events.columns:

            df_events[col] = pd.to_datetime(
                df_events[col],
                errors="coerce",
                utc=True
            )

    # --------------------------------------------------------
    # 6. Création de colonnes standardisées
    # --------------------------------------------------------

    # Dates
    if "firstdate_begin" in df_events.columns:
        df_events["date_start"] = df_events["firstdate_begin"]

    if "lastdate_end" in df_events.columns:
        df_events["date_end"] = df_events["lastdate_end"]

    # Lieu
    location_columns = [
        "location_name",
        "location_address",
        "location_postalcode",
        "location_city",
    ]

    available_location_columns = [
        col for col in location_columns
        if col in df_events.columns
    ]

    if available_location_columns:

        df_events["location"] = (
            df_events[available_location_columns]
            .fillna("")
            .astype(str)
            .agg(", ".join, axis=1)
        )

        df_events["location"] = (
            df_events["location"]
            .str.replace(r"(,\s*)+", ", ", regex=True)
            .str.strip(" ,")
        )

    # Description
    if "description_fr" in df_events.columns:
        df_events["description"] = df_events["description_fr"]

    # Titre
    if "title_fr" in df_events.columns:
        df_events["title"] = df_events["title_fr"]

    print("\nNettoyage terminé.")
    print(f"Nombre d'événements conservés : {len(df_events)}")

    return df_events