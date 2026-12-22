
import re
import unicodedata
from datetime import datetime, timezone

from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from scripts.embedding import model
from scripts.faiss import load_faiss_index, search_events


load_dotenv()


# ============================================================
# INITIALISATION
# ============================================================

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.2
)

index, metadata = load_faiss_index(
    "models/events.index",
    "models/events_metadata.json"
)


# ============================================================
# GESTION DES DATES
# ============================================================

def parse_event_date(value):
    """
    Convertit une date issue des métadonnées en datetime UTC.
    """
    if not value:
        return None

    try:
        date = datetime.fromisoformat(str(value))

        if date.tzinfo is None:
            date = date.replace(tzinfo=timezone.utc)

        return date.astimezone(timezone.utc)

    except (ValueError, TypeError):
        return None


def is_past_search(question):
    """
    Détermine si l'utilisateur recherche explicitement
    des événements passés.
    """
    question = normalize_text(question)

    past_keywords = [
        "passe",
        "historique",
        "ont eu lieu",
        "a eu lieu",
        "etaient",
        "etait",
        "hier",
        "la semaine derniere",
        "le mois dernier",
        "l annee derniere",
    ]

    return any(keyword in question for keyword in past_keywords)


def normalize_text(text):
    """
    Normalise un texte pour faciliter les comparaisons.
    """
    text = unicodedata.normalize("NFKD", str(text))
    text = "".join(
        char for char in text
        if not unicodedata.combining(char)
    )

    return re.sub(r"\s+", " ", text.lower()).strip()


# ============================================================
# RECHERCHE DES ÉVÉNEMENTS
# ============================================================

def retrieve_events(question, history=None, top_k=5):

    now = datetime.now(timezone.utc)

    # Reconstituer une question de recherche avec le contexte
    # des derniers messages utilisateur.
    previous_questions = []

    if history:
        previous_questions = [
            user_message
            for user_message, _ in history[-2:]
        ]

    retrieval_query = " ".join(
        previous_questions + [question]
    )

    # Recherche élargie pour compenser les événements passés
    # qui peuvent occuper les premières positions FAISS.
    results = search_events(
        retrieval_query,
        model,
        index,
        metadata,
        top_k=min(top_k * 50, index.ntotal)
    )

    # Par défaut, on recherche des événements à venir.
    # Les recherches historiques conservent les événements passés.
    historical_search = is_past_search(retrieval_query)

    filtered_events = []

    for event in results:

        date_end = parse_event_date(
            event.get("date_end") or event.get("lastdate_end")
        )

        # Écarter les événements terminés pour une recherche
        # de sorties à venir.
        if not historical_search:
            if date_end is None or date_end < now:
                continue

        filtered_events.append(event)

    # Regrouper les occurrences d'une même activité.
    grouped_events = {}

    for event in filtered_events:

        title = normalize_text(event.get("title", ""))
        location = normalize_text(
            event.get("location_name")
            or event.get("location_city", "")
        )

        group_key = (title, location)

        if group_key not in grouped_events:
            grouped_events[group_key] = {
                **event,
                "occurrences": []
            }

        occurrence = {
            "date_start": event.get("date_start"),
            "date_end": event.get("date_end"),
            "canonicalurl": event.get("canonicalurl")
        }

        grouped_events[group_key]["occurrences"].append(
            occurrence
        )

        # Garder le meilleur score de similarité du groupe.
        grouped_events[group_key]["similarity"] = max(
            grouped_events[group_key]["similarity"],
            event.get("similarity", 0)
        )

    unique_events = list(grouped_events.values())

    # Trier les occurrences par date.
    for event in unique_events:
        event["occurrences"].sort(
            key=lambda occurrence: (
                occurrence["date_start"] or ""
            )
        )

    # Trier les activités par pertinence sémantique.
    unique_events.sort(
        key=lambda event: event.get("similarity", 0),
        reverse=True
    )

    return unique_events[:top_k]


# ============================================================
# CONSTRUCTION DU CONTEXTE
# ============================================================

def format_context(events):

    if not events:
        return "Aucun événement pertinent trouvé."

    context = []

    for i, event in enumerate(events, start=1):

        description = event.get("description", "")

        occurrence_lines = []

        for occurrence in event.get("occurrences", []):

            occurrence_lines.append(
                f"- Début : {occurrence.get('date_start', 'Non renseigné')} "
                f"| Fin : {occurrence.get('date_end', 'Non renseignée')} "
                f"| URL : {occurrence.get('canonicalurl', 'Non renseignée')}"
            )

        occurrences_text = "\n".join(occurrence_lines)

        context.append(
            f"""
Événement {i}

Titre : {event.get('title', 'Non renseigné')}

Description : {description}

Lieu : {event.get('location', 'Non renseigné')}

Occurrences disponibles :
{occurrences_text}

Pertinence sémantique : {event.get('similarity', 0):.3f}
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
d'événements culturels et de loisirs.

Tu réponds toujours en français.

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

4. Présente les recommandations de manière claire et naturelle.

5. Mentionne les dates et les lieux lorsqu'ils sont disponibles.

6. Lorsqu'une activité possède plusieurs occurrences,
   présente-la une seule fois et indique les dates disponibles.

7. Personnalise tes recommandations selon les préférences
   exprimées dans l'historique de conversation.

8. Si les informations sont insuffisantes, pose une question
   pour mieux comprendre la demande.

9. Ne présente pas le score de similarité comme une
   probabilité de pertinence.

10. N'invente jamais de prix, de conditions d'accès,
    d'horaires ou de disponibilités.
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

rag_chain = prompt | llm | StrOutputParser()


# ============================================================
# CHATBOT
# ============================================================

def chatbot(question, history=None):

    if history is None:
        history = []

    # 1. Recherche sémantique, filtrage et regroupement.
    events = retrieve_events(
        question,
        history=history,
        top_k=5
    )

    # 2. Construction du contexte.
    context = format_context(events)

    # 3. Formatage de l'historique.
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
