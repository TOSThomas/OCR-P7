import pandas as pd


def split_text(text, chunk_size=500, overlap=100):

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


def create_chunks(df, column="description_fr"):

    records = []

    for _, row in df.iterrows():

        chunks = split_text(row[column])

        for chunk_id, chunk in enumerate(chunks):

            records.append({
                "uid": row["uid"],
                "title": row["title_fr"],
                "chunk_id": chunk_id,
                "text": chunk,
                "date_start": row.get("date_start"),
                "date_end": row.get("date_end"),
                "location": row.get("location"),
                "description": row.get("description_fr")
            })

    return pd.DataFrame(records)