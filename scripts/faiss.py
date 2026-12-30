
import faiss
import numpy as np
import json
import os


# ============================================================
# CREATION DE L'INDEX
# ============================================================

def create_faiss_index(embeddings, chunks, output_dir="models"):
    """
    Crée un index FAISS à partir des embeddings
    et sauvegarde les métadonnées des événements.
    """

    vectors = np.asarray(embeddings, dtype="float32")

    if vectors.ndim != 2 or vectors.shape[0] == 0:
        raise ValueError("Les embeddings sont vides ou invalides.")

    if len(vectors) != len(chunks):
        raise ValueError(
            "Le nombre d'embeddings doit correspondre au nombre de chunks."
        )

    # Normalisation des vecteurs pour utiliser la similarité cosinus
    faiss.normalize_L2(vectors)

    dimension = vectors.shape[1]

    # Création de l'index
    index = faiss.IndexFlatIP(dimension)
    index.add(vectors)

    # Création du dossier de sauvegarde
    os.makedirs(output_dir, exist_ok=True)

    # Sauvegarde de l'index
    index_path = os.path.join(output_dir, "events.index")
    faiss.write_index(index, index_path)

    # Sauvegarde des métadonnées
    metadata = chunks.to_dict(orient="records")
    metadata = sanitize_json(metadata)

    metadata_path = os.path.join(
        output_dir,
        "events_metadata.json"
    )

    with open(metadata_path, "w", encoding="utf-8") as file:
        json.dump(
            metadata,
            file,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
            default=str
        )

    print("\nIndex FAISS créé.")
    print(f"Nombre de vecteurs : {index.ntotal}")
    print(f"Dimensions : {dimension}")

    return index


# ============================================================
# CHARGEMENT DE L'INDEX
# ============================================================

def load_faiss_index(
    index_path="models/events.index",
    metadata_path="models/events_metadata.json"
):
    """Charge l'index FAISS et les métadonnées."""

    index = faiss.read_index(index_path)

    with open(metadata_path, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    if index.ntotal != len(metadata):
        raise ValueError(
            "L'index et les métadonnées ne contiennent pas "
            "le même nombre d'éléments."
        )

    return index, metadata


# ============================================================
# RECHERCHE SEMANTIQUE
# ============================================================

def search_events(query, model, index, metadata, top_k=5):
    """
    Recherche les événements les plus proches
    d'une question grâce à leurs embeddings.
    """

    if not query or not query.strip():
        raise ValueError("La question ne peut pas être vide.")

    if top_k <= 0:
        raise ValueError("top_k doit être supérieur à zéro.")

    if index.ntotal == 0:
        return []

    # Transformation de la question en vecteur
    query_vector = model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True
    ).astype("float32")

    # Recherche des vecteurs les plus proches
    number_results = min(top_k, index.ntotal)

    scores, indices = index.search(
        query_vector,
        number_results
    )

    results = []

    for score, idx in zip(scores[0], indices[0]):

        if idx == -1:
            continue

        event = metadata[idx].copy()
        event["similarity"] = float(score)

        results.append(event)

    return results


# ============================================================
# CONVERSION DES DONNEES POUR JSON
# ============================================================

def sanitize_json(value):
    """Convertit les valeurs numériques en types compatibles JSON."""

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
