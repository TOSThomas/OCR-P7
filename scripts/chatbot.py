
from datetime import datetime
from zoneinfo import ZoneInfo

from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from scripts.embedding import model
from scripts.faiss import load_faiss_index, search_events


# ============================================================
# INITIALISATION
# ============================================================

load_dotenv()

llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    temperature=0.2
)

index, metadata = load_faiss_index(
    "models/events.index",
    "models/events_metadata.json"
)


# ============================================================
# RECHERCHE DES EVENEMENTS
# ============================================================


def retrieve_events(question, history=None, top_k=5):
    results = search_events(
        question, model, index, metadata, top_k=top_k * 10
    )

    now = datetime.now(ZoneInfo("Europe/Paris"))

    unique_events = []
    seen_events = set()

    for event in results:
        event_id = event.get("uid") or event.get("title")

        if event_id in seen_events:
            continue

        # Récupération de la date de fin de l'événement
        date_end = (
            event.get("date_end")
            or event.get("lastdate_end")
            or event.get("lastdate_begin")
        )

        # Exclusion des événements terminés
        if date_end:
            try:
                event_date = datetime.fromisoformat(str(date_end))

                if event_date.tzinfo is None:
                    event_date = event_date.replace(
                        tzinfo=ZoneInfo("UTC")
                    )

                event_date = event_date.astimezone(
                    ZoneInfo("Europe/Paris")
                )

                if event_date < now:
                    continue

            except (ValueError, TypeError):
                continue
        else:
            # Sans date de fin exploitable, on ne recommande pas l'événement
            continue

        seen_events.add(event_id)
        unique_events.append(event)

        if len(unique_events) >= top_k:
            break

    return unique_events



# ============================================================
# FORMATAGE DES DATES
# ============================================================

def format_date(value):
    """Convertit une date en format français."""

    if not value:
        return "Non renseignée"

    try:
        date = datetime.fromisoformat(str(value))

        if date.tzinfo is None:
            date = date.replace(tzinfo=ZoneInfo("UTC"))

        date = date.astimezone(ZoneInfo("Europe/Paris"))

        return date.strftime("%d/%m/%Y à %Hh%M")

    except (ValueError, TypeError):
        return "Non renseignée"


# ============================================================
# CONSTRUCTION DU CONTEXTE
# ============================================================

def format_context(events):
    """Prépare les événements pour Gemini."""

    if not events:
        return "Aucun événement pertinent trouvé."

    context = []

    for i, event in enumerate(events, start=1):

        title = event.get("title") or "Non renseigné"
        description = event.get("description") or "Non renseignée"
        location = event.get("location") or "Non renseigné"
        conditions = event.get("conditions_fr") or "Non renseignées"
        url = event.get("canonicalurl") or "Non renseigné"

        date_start = format_date(
            event.get("date_start") or event.get("firstdate_begin")
        )

        date_end = format_date(
            event.get("date_end") or event.get("lastdate_end")
        )

        context.append(
            f"""
Événement {i}

Titre : {title}
Description : {description}
Lieu : {location}
Date de début : {date_start}
Date de fin : {date_end}
Tarifs et conditions : {conditions}
Lien : {url}
"""
        )

    return "\n".join(context)


# ============================================================
# PROMPT LANGCHAIN
# ============================================================

prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
Tu es un assistant spécialisé dans la recommandation
d'événements culturels et de loisirs à Paris.

Tu réponds toujours en français.

Tu disposes des événements suivants :

{context}

Respecte impérativement les règles suivantes :

1. Utilise uniquement les informations fournies.
2. Ne crée jamais de faux événements.
3. Ne complète pas les informations manquantes par des suppositions.
4. Présente les événements de manière claire et naturelle.
5. Indique les dates, les lieux et les tarifs lorsqu'ils sont disponibles.
6. Si aucun événement pertinent n'est fourni, indique-le clairement.
7. Si une information est absente, précise qu'elle n'est pas renseignée.
8. Ne présente jamais un score de similarité comme une probabilité.
9. Ne présente jamais un score de similarité comme une probabilité.
10. Ta base de données contient uniquement des événements situés à Paris.
11. Si l'utilisateur demande explicitement des événements dans une autre ville que Paris, indique que cette ville n'est pas couverte par ta base de données.
12. Dans ce cas, ne propose aucun événement parisien en remplacement.
13. Ne prétends jamais disposer d'événements dans une ville qui n'est pas couverte.

"""
    ),
    (
        "human",
        """
Historique de la conversation :

{history}

Question :

{question}
"""
    )
])

rag_chain = prompt | llm | StrOutputParser()


# ============================================================
# CHATBOT
# ============================================================

def chatbot(question, history=None):
    """
    Recherche des événements et génère une réponse avec Gemini.

    Retourne :
    - La réponse du chatbot.
    - La liste des événements retrouvés.
    """

    if not question or not question.strip():
        raise ValueError("La question ne peut pas être vide.")

    if history is None:
        history = []

    # 1. Recherche des événements.
    events = retrieve_events(
        question,
        history=history,
        top_k=5
    )

    # 2. Construction du contexte.
    context = format_context(events)

    # 3. Préparation de l'historique.
    formatted_history = ""

    for user_message, bot_message in history:
        formatted_history += (
            f"Utilisateur : {user_message}\n"
            f"Assistant : {bot_message}\n"
        )

    # 4. Génération de la réponse.
    response = rag_chain.invoke({
        "context": context,
        "history": formatted_history,
        "question": question
    })

    return response, events
