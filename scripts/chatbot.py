
import os
from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from scripts.embedding import model
from scripts.faiss import load_faiss_index, search_events


load_dotenv()

# Initialisation de Gemini
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.2
)

# Chargement de FAISS et des métadonnées
index, metadata = load_faiss_index(
    "models/events.index",
    "models/events_metadata.json"
)


def retrieve_events(question, top_k=5):

    results = search_events(
        question,
        model,
        index,
        metadata,
        top_k=top_k * 3
    )

    unique_events = []
    seen = set()

    for event in results:

        uid = event["uid"]

        if uid not in seen:
            seen.add(uid)
            unique_events.append(event)

        if len(unique_events) == top_k:
            break

    return unique_events


def format_context(events):

    if not events:
        return "Aucun événement pertinent trouvé."

    context = []

    for i, event in enumerate(events, start=1):

        description = event.get("description", "")

        context.append(
            f"""
            Événement {i}

            Titre : {event.get('title', 'Non renseigné')}

            Description : {description}

            Date de début : {event.get('date_start', 'Non renseignée')}

            Date de fin : {event.get('date_end', 'Non renseignée')}

            Lieu : {event.get('location', 'Non renseigné')}

            Pertinence : {event.get('similarity', 0):.3f}
            """
        )

    return "\n".join(context)


prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
        Tu es un assistant spécialisé dans la recommandation
        d'événements culturels et de loisirs.

        Tu dois répondre en français.

        Tu disposes d'une base de données contenant des événements
        récupérés depuis OpenAgenda.

        Voici les événements retrouvés dans la base :

        {context}

        Règles à respecter :

        1. Utilise uniquement les informations présentes
           dans les événements fournis.

        2. Ne crée jamais de faux événements.

        3. Si aucun événement ne correspond à la demande,
           indique-le clairement.

        4. Présente les événements de manière claire et naturelle.

        5. Mentionne les dates et les lieux lorsqu'ils sont disponibles.

        6. Personnalise tes recommandations selon les préférences
           exprimées par l'utilisateur.

        7. Si les informations sont insuffisantes, pose une question
           pour mieux comprendre la demande.

        8. Ne présente pas le score de similarité comme une
           probabilité de pertinence.
        """
    ),
    (
        "human",
        """
        Historique de la conversation :

        {history}

        Question de l'utilisateur :

        {question}

        Propose une réponse adaptée à sa demande.
        """
    )
])

# Construction de la chaîne LangChain
rag_chain = prompt | llm | StrOutputParser()


def chatbot(question, history=None):

    if history is None:
        history = []

    # 1. Recherche dans FAISS
    events = retrieve_events(question, top_k=5)

    # 2. Construction du contexte
    context = format_context(events)

    # 3. Formatage de l'historique
    formatted_history = ""

    for user_message, bot_message in history:
        formatted_history += (
            f"Utilisateur : {user_message}\n"
            f"Assistant : {bot_message}\n"
        )

    # 4. Génération de la réponse
    response = rag_chain.invoke({
        "context": context,
        "history": formatted_history,
        "question": question
    })

    return response, events
