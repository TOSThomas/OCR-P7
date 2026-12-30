
import json
import pandas as pd


# ============================================================
# UTILITAIRES
# ============================================================

def get_text_value(row, column):
    """Récupère une valeur sous forme de texte."""

    value = row.get(column)

    if value is None:
        return ""

    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False)

    if pd.isna(value):
        return ""

    return str(value).strip()


def get_structured_value(row, column):
    """Conserve les valeurs structurées lorsqu'elles existent."""

    value = row.get(column)

    if value is None:
        return None

    if isinstance(value, (list, dict)):
        return value

    if pd.isna(value):
        return None

    if isinstance(value, str):
        value = value.strip()

        if not value:
            return None

        try:
            return json.loads(value)
        except (ValueError, TypeError):
            return value

    return value


# ============================================================
# DECOUPAGE DU TEXTE
# ============================================================

def split_text(text, chunk_size=500, overlap=100):
    """
    Découpe un texte en morceaux de taille limitée.
    Le chevauchement conserve le contexte entre deux morceaux.
    """

    if not isinstance(text, str) or not text.strip():
        return []

    words = text.split()
    chunks = []
    current_chunk = []
    current_length = 0

    for word in words:

        word_length = len(word) + 1

        if current_length + word_length > chunk_size and current_chunk:

            chunks.append(" ".join(current_chunk))

            overlap_words = []
            overlap_length = 0

            for previous_word in reversed(current_chunk):

                length = len(previous_word) + 1

                if overlap_length + length > overlap:
                    break

                overlap_words.insert(0, previous_word)
                overlap_length += length

            current_chunk = overlap_words
            current_length = overlap_length

        current_chunk.append(word)
        current_length += word_length

    if current_chunk:
        chunks.append(" ".join(current_chunk))

    return chunks


# ============================================================
# CREATION DES CHUNKS
# ============================================================

def create_chunks(df, chunk_size=500, overlap=100):
    """
    Transforme les événements de Paris en documents
    utilisables pour la recherche sémantique.
    """

    if df.empty:
        print("Aucun événement à transformer.")
        return pd.DataFrame()

    # Sécurité : on ne conserve que les événements parisiens.
    if "location_city" not in df.columns:
        raise ValueError("La colonne location_city est absente.")

    df = df[
        df["location_city"]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.casefold()
        == "paris"
    ].copy()

    if df.empty:
        print("Aucun événement situé à Paris.")
        return pd.DataFrame()

    records = []

    for _, row in df.iterrows():

        uid = get_text_value(row, "uid")
        title = get_text_value(row, "title")
        description = get_text_value(row, "description")
        keywords = get_text_value(row, "keywords_fr")

        if not title:
            continue

        # Informations utiles à la recherche
        location = get_text_value(row, "location")
        location_name = get_text_value(row, "location_name")
        location_address = get_text_value(row, "location_address")

        conditions = get_text_value(row, "conditions_fr")

        # Construction du texte à vectoriser
        text_parts = [
            f"Titre : {title}"
        ]

        if keywords:
            text_parts.append(f"Mots-clés : {keywords}")

        if description:
            text_parts.append(f"Description : {description}")

        if location_name:
            text_parts.append(f"Lieu : {location_name}")

        if location_address:
            text_parts.append(f"Adresse : {location_address}")

        if conditions and conditions != "0":
            text_parts.append(f"Tarifs : {conditions}")

        enriched_text = "\n".join(text_parts)

        # Découpage du texte
        chunks = split_text(
            enriched_text,
            chunk_size=chunk_size,
            overlap=overlap
        )

        # Métadonnées conservées pour les réponses du chatbot
        for chunk_id, chunk in enumerate(chunks):

            records.append({
                "uid": uid,
                "title": title,
                "chunk_id": chunk_id,
                "text": chunk,

                "description": description,
                "keywords_fr": keywords,

                "firstdate_begin": row.get("firstdate_begin"),
                "firstdate_end": row.get("firstdate_end"),
                "lastdate_begin": row.get("lastdate_begin"),
                "lastdate_end": row.get("lastdate_end"),
                "date_start": row.get("date_start"),
                "date_end": row.get("date_end"),

                "location": location,
                "location_name": location_name,
                "location_address": location_address,
                "location_postalcode": get_text_value(
                    row, "location_postalcode"
                ),
                "location_city": "Paris",

                "canonicalurl": get_text_value(row, "canonicalurl"),

                "conditions_fr": conditions,
                "registration": get_structured_value(
                    row, "registration"
                ),

                "age_min": get_structured_value(row, "age_min"),
                "age_max": get_structured_value(row, "age_max"),

                "accessibility_label_fr": get_text_value(
                    row, "accessibility_label_fr"
                ),
                "location_access_fr": get_text_value(
                    row, "location_access_fr"
                ),
            })

    chunks_df = pd.DataFrame(records)

    print("\nCréation des chunks terminée.")
    print(f"Événements traités : {df['uid'].nunique()}")
    print(f"Chunks générés : {len(chunks_df)}")

    return chunks_df
