import pandas as pd
from scripts.preprocessing import recuperer_agenda, analyser_df, nettoyer_df
from scripts.chunk import create_chunks
from scripts.embedding import generate_embeddings, model
from scripts.faiss import create_faiss_index, search_events

RECUPERER_OPENAGENDA = False

if RECUPERER_OPENAGENDA:
    df_events = recuperer_agenda()
    df_events.to_csv("ressources/evenements.csv", index=False, encoding="utf-8-sig")
else:
    df_events = pd.read_csv("ressources/evenements.csv")

analyser_df(df_events)
df_events = nettoyer_df(df_events)

chunks = create_chunks(df_events)
print(f"Chunks : {len(chunks)}")

embeddings = generate_embeddings(chunks["text"].tolist())
print(f"Dimensions : {embeddings.shape}")

index = create_faiss_index(embeddings, chunks, output_dir="models")
print("Faiss ok")

# Test recherche
results = search_events(
    "Exposition artistique et culturelle à Paris",
    model,
    index,
    chunks.to_dict(orient="records"),
    top_k=5
)

for event in results:
    print(event["title"], event["similarity"])


from scripts.chatbot import chatbot

# Historique de la conversation
history = []

print("\n===== CHATBOT EVENEMENTS =====")
print("Pose tes questions sur les événements.")
print("Tape 'quit' pour quitter.\n")

while True:

    question = input("Vous : ")

    if question.lower() in ["quit", "exit", "q"]:
        print("Chatbot : À bientôt !")
        break

    try:

        response, events = chatbot(
            question,
            history
        )

        print("\nChatbot :", response)

        # Conservation de la conversation
        history.append((question, response))

    except Exception as e:
        print("Erreur :", e)

    print("\n" + "-" * 50 + "\n")
