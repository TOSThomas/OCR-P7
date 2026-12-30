import faiss
import numpy as np
import json
import os


def create_faiss_index(embeddings, chunks, output_dir="models"):

    vectors = np.asarray(embeddings, dtype="float32")

    if vectors.ndim != 2 or vectors.shape[0] == 0:
        raise ValueError("Embeddings vides et/ou invalides")

    if len(vectors) != len(chunks):
        raise ValueError("Nombre d'embedding != chunks")

    # On normalise pour le cosinus
    faiss.normalize_L2(vectors)
    dimension = vectors.shape[1]

    # On crée l'index
    index = faiss.IndexFlatIP(dimension)
    index.add(vectors)

    # On sauvegarde
    os.makedirs(output_dir, exist_ok=True)
    index_path = os.path.join(output_dir, "events.index")
    faiss.write_index(index, index_path)
    metadata = chunks.to_dict(orient="records")
    metadata = sanitize_json(metadata)
    metadata_path = os.path.join(output_dir, "events_metadata.json")

    with open(metadata_path, "w", encoding="utf-8") as file:
        json.dump(
            metadata,
            file,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
            default=str
        )

    print("\nIndex FAISS OK")
    print(f"Nombre de vecteurs : {index.ntotal}")
    print(f"Dimensions : {dimension}")

    return index


def load_faiss_index(index_path="models/events.index", metadata_path="models/events_metadata.json"):
    
    index = faiss.read_index(index_path)

    with open(metadata_path, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    if index.ntotal != len(metadata):
        raise ValueError("Index et metadata != éléments")

    return index, metadata


def search_events(query, model, index, metadata, top_k=5):

    if not query or not query.strip():
        raise ValueError("Question vide")

    if top_k <= 0:
        raise ValueError("top_k doit être > 0")

    if index.ntotal == 0:
        return []

    # On transformation la question en vecteur
    query_vector = model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True
    ).astype("float32")

    # Puis on cherche
    number_results = min(top_k, index.ntotal)
    scores, indices = index.search(query_vector, number_results)
    results = []

    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            continue

        event = metadata[idx].copy()
        event["similarity"] = float(score)
        results.append(event)

    return results


def sanitize_json(value):
    # Pour convertir les num en JSON

    if isinstance(value, dict):
        return {
            key: sanitize_json(item)
            for key, item in value.items()
        }

    if isinstance(value, list):
        return [
            sanitize_json(item)
            for item in value
        ]

    if isinstance(value, (float, np.floating)):
        if not np.isfinite(value):
            return None

        return float(value)

    if isinstance(value, np.integer):
        return int(value)

    return value