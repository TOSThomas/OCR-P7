
import faiss
import numpy as np
import json
import os


def create_faiss_index(embeddings, chunks, output_dir="models"):

    os.makedirs(output_dir, exist_ok=True)

    vectors = np.asarray(
        embeddings,
        dtype="float32"
    )

    # Vérification des dimensions
    if len(vectors) != len(chunks):
        raise ValueError("Le nombre d'embeddings doit correspondre au nombre de chunks.")

    if vectors.ndim != 2 or vectors.shape[0] == 0:
        raise ValueError("Embeddings invalides ou vides.")

    # On normalise et crée l'index
    faiss.normalize_L2(vectors)
    dimension = vectors.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index.add(vectors)

    # Puis on sauvegarde
    faiss.write_index(
        index,
        os.path.join(output_dir, "events.index")
    )
    metadata = chunks.to_dict(orient="records")

    with open(os.path.join(output_dir, "events_metadata.json"), "w", encoding="utf-8") as file:
        json.dump(
            metadata,
            file,
            ensure_ascii=False,
            indent=2,
            default=str
        )

    print("Faiss OK")
    print(f"Nombre de vecteurs : {index.ntotal}")
    print(f"Dimension : {dimension}")
    return index


def load_faiss_index(index_path="models/events.index", metadata_path="models/events_metadata.json"):

    index = faiss.read_index(index_path)

    with open(metadata_path, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    return index, metadata


def search_events(query, model, index, metadata, top_k=5):

    # J'encode
    query_vector = model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True
    ).astype("float32")

    # Et je recherche
    top_k = min(top_k, index.ntotal)
    scores, indices = index.search(query_vector, top_k)

    results = []

    for score, idx in zip(scores[0], indices[0]):

        if idx == -1:
            continue

        event = metadata[idx].copy()
        event["similarity"] = float(score)
        results.append(event)

    return results