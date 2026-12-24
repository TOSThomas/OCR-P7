
import json
import pandas as pd


def is_valid_description(text):
    """Vérifie qu'une description contient au moins un caractère alphanumérique."""
    if not isinstance(text, str):
        return False

    return any(char.isalnum() for char in text)


def split_text(text, chunk_size=500, overlap=100):
    """Découpe un texte en chunks avec chevauchement."""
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


def get_text_value(row, column):
    """Récupère une valeur textuelle exploitable."""
    value = row.get(column)

    if value is None:
        return ""

    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False)

    if pd.isna(value):
        return ""

    return str(value).strip()


def get_structured_value(row, column):
    value = row.get(column)

    if value is None:
        return None

    if isinstance(value, (list, dict)):
        return value

    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass

    if isinstance(value, str):
        value = value.strip()

        if not value:
            return None

        try:
            return json.loads(value)
        except (ValueError, TypeError):
            return value

    return value


def get_attendance_label(row):
    """Récupère uniquement le libellé français du mode de participation."""
    value = get_structured_value(row, "attendancemode")

    if isinstance(value, str):
        try:
            value = json.loads(value)
        except (ValueError, TypeError):
            return value

    if isinstance(value, dict):
        label = value.get("label", {})

        if isinstance(label, dict):
            return label.get("fr", "")

    return ""


def create_chunks(df, chunk_size=500, overlap=100):
    """
    Transforme les événements en documents enrichis.

    Les informations tarifaires, de réservation et
    d'accessibilité sont conservées dans les métadonnées.
    """

    if df.empty:
        return pd.DataFrame()

    records = []

    for _, row in df.iterrows():

        uid = get_text_value(row, "uid")
        title = get_text_value(row, "title")
        description = get_text_value(row, "description_fr")
        keywords = get_text_value(row, "keywords_fr")

        if not is_valid_description(description):
            description = ""

        # Informations géographiques
        location_name = get_text_value(row, "location_name")
        location_address = get_text_value(row, "location_address")
        location_city = get_text_value(row, "location_city")
        location_postalcode = get_text_value(row, "location_postalcode")

        # Informations tarifaires et pratiques
        conditions = get_text_value(row, "conditions_fr")
        location_access = get_text_value(row, "location_access_fr")
        accessibility_label = get_text_value(
            row, "accessibility_label_fr"
        )
        accessibility = get_text_value(row, "accessibility")
        attendance_mode = get_attendance_label(row)

        age_min = get_structured_value(row, "age_min")
        age_max = get_structured_value(row, "age_max")

        registration = get_structured_value(row, "registration")

        # Construction du texte utilisé pour les embeddings
        text_parts = []

        if title:
            text_parts.append(f"Titre : {title}")

        if keywords:
            text_parts.append(f"Mots-clés : {keywords}")

        if description:
            text_parts.append(f"Description : {description}")

        if location_name:
            text_parts.append(f"Lieu : {location_name}")

        if location_address:
            text_parts.append(f"Adresse : {location_address}")

        if location_postalcode:
            text_parts.append(f"Code postal : {location_postalcode}")

        if location_city:
            text_parts.append(f"Ville : {location_city}")

        if conditions and conditions != "0":
            text_parts.append(f"Tarifs et conditions : {conditions}")

        if attendance_mode:
            text_parts.append(f"Mode de participation : {attendance_mode}")

        if pd.notna(age_min) or pd.notna(age_max):
            text_parts.append(
                f"Âge : de {age_min if pd.notna(age_min) else 'non précisé'} "
                f"à {age_max if pd.notna(age_max) else 'non précisé'} ans"
            )

        if accessibility_label:
            text_parts.append(
                f"Accessibilité : {accessibility_label}"
            )

        enriched_text = "\n".join(text_parts)

        chunks = split_text(
            enriched_text,
            chunk_size=chunk_size,
            overlap=overlap
        )

        for chunk_id, chunk in enumerate(chunks):

            records.append({
                # Identifiants et texte
                "uid": uid,
                "title": title,
                "chunk_id": chunk_id,
                "text": chunk,

                # Dates
                "firstdate_begin": row.get("firstdate_begin"),
                "firstdate_end": row.get("firstdate_end"),
                "lastdate_begin": row.get("lastdate_begin"),
                "lastdate_end": row.get("lastdate_end"),
                "date_start": row.get("firstdate_begin"),
                "date_end": row.get("lastdate_end"),

                # Localisation
                "location": get_text_value(row, "location"),
                "location_name": location_name,
                "location_address": location_address,
                "location_postalcode": location_postalcode,
                "location_city": location_city,
                "location_region": get_text_value(
                    row, "location_region"
                ),
                "latitude": row.get("location_coordinates.lat"),
                "longitude": row.get("location_coordinates.lon"),

                # Description
                "description": description,
                "canonicalurl": get_text_value(row, "canonicalurl"),
                "keywords_fr": keywords,

                # Tarifs et réservation
                "conditions_fr": conditions,
                "registration": registration,

                # Accessibilité et participation
                "location_access_fr": location_access,
                "accessibility": accessibility,
                "accessibility_label_fr": accessibility_label,
                "attendancemode": attendance_mode,

                # Âge
                "age_min": age_min,
                "age_max": age_max,
            })

    chunks_df = pd.DataFrame(records)

    print("\nCréation des chunks terminée.")
    print(f"Événements traités : {df['uid'].nunique()}")
    print(f"Chunks générés : {len(chunks_df)}")

    return chunks_df
