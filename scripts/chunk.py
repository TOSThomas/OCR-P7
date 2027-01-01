import json
import pandas as pd


def get_text_value(row, column):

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


def split_text(text, chunk_size=500, overlap=100):
    
    if not isinstance(text, str) or not text.strip():
        return []

    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Paramètres invalides")

    # On sépare le texte
    text = text.strip()
    chunks = []

    step = chunk_size - overlap

    # Et on assemble les morceaux de texte en différents chunks
    for start in range(0, len(text), step):
        chunk = text[start:start + chunk_size]
        chunks.append(chunk)

    return chunks


def create_chunks(df, chunk_size=500, overlap=100):

    if df.empty:
        print("Evénement absent")
        return pd.DataFrame()

    # Je massure juste qu'on a des événements à Paris
    if "location_city" not in df.columns:
        raise ValueError("location_city absente")

    df = df[df["location_city"].fillna("").astype(str).str.strip().str.casefold() == "paris"].copy()

    if df.empty:
        print("Aucun événement à Paris")
        return pd.DataFrame()

    records = []

    for _, row in df.iterrows():

        uid = get_text_value(row, "uid")
        title = get_text_value(row, "title")
        description = get_text_value(row, "description")
        keywords = get_text_value(row, "keywords_fr")

        if not title:
            continue

        location = get_text_value(row, "location")
        location_name = get_text_value(row, "location_name")
        location_address = get_text_value(row, "location_address")
        conditions = get_text_value(row, "conditions_fr")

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

        # Et la découpe
        chunks = split_text(enriched_text, chunk_size=chunk_size, overlap=overlap)

        # Puis on garde les métadonnées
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