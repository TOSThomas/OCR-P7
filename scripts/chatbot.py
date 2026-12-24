
import re
import unicodedata
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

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
    model="gemini-3.5-flash-lite",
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


def format_event_datetime(value):
    date = parse_event_date(value)

    if date is None:
        return "Non renseignée"

    paris_timezone = ZoneInfo("Europe/Paris")
    date = date.astimezone(paris_timezone)

    return date.strftime("%d/%m/%Y à %Hh%M")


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


def extract_department_code(question):
    question = normalize_text(question)

    departments = {
        "75": ["paris"],
        "77": ["seine-et-marne", "seine et marne"],
        "78": ["yvelines"],
        "91": ["essonne"],
        "92": ["hauts-de-seine", "hauts de seine"],
        "93": ["seine-saint-denis", "seine saint denis"],
        "94": ["val-de-marne", "val de marne"],
        "95": ["val-d-oise", "val d-oise", "val d oise"],
    }

    # Recherche par nom de département.
    for code, names in departments.items():
        for name in names:
            if name in question:
                return code

    # Recherche par numéro de département :
    # "dans le 78", "dans le département 78", etc.
    match = re.search(
        r"\b(?:departement\s*)?(?:dans\s+le\s+)?(75|77|78|91|92|93|94|95)\b",
        question
    )

    if match:
        return match.group(1)

    return None


def extract_city(question, events_metadata):
    """
    Détecte une ville présente dans la question
    à partir des villes disponibles dans les métadonnées.
    """

    normalized_question = normalize_text(question)

    cities = {
        normalize_text(event.get("location_city"))
        for event in events_metadata
        if isinstance(event.get("location_city"), str)
        and event.get("location_city").strip()
    }

    # Tester les noms les plus longs en premier
    # pour éviter les correspondances partielles.
    for city in sorted(cities, key=len, reverse=True):

        pattern = rf"(?<!\w){re.escape(city)}(?!\w)"

        if re.search(pattern, normalized_question):
            return city

    return None


def remove_location_from_query(question, city=None):

    question = normalize_text(question)

    # Supprimer la ville détectée.
    if city:
        pattern = rf"(?<!\w){re.escape(city)}(?!\w)"
        question = re.sub(pattern, " ", question)

    locations = [
        "paris",
        "seine-et-marne",
        "seine et marne",
        "yvelines",
        "essonne",
        "hauts-de-seine",
        "hauts de seine",
        "seine-saint-denis",
        "seine saint denis",
        "val-de-marne",
        "val de marne",
        "val-d-oise",
        "val d-oise",
        "val d oise"
    ]

    for location in locations:
        question = re.sub(
            rf"\b(?:a|dans|sur)\s+(?:le\s+|les\s+)?{re.escape(location)}\b",
            " ",
            question
        )

    # Supprimer les références aux départements.
    question = re.sub(
        r"\bdans\s+le\s+departement\s+(75|77|78|91|92|93|94|95)\b",
        " ",
        question
    )

    question = re.sub(r"\b(?:a|dans|sur)\s*$", "", question)

    return re.sub(r"\s+", " ", question).strip()


def extract_period(question):
    question = normalize_text(question)

    months = {
        "janvier": 1,
        "fevrier": 2,
        "mars": 3,
        "avril": 4,
        "mai": 5,
        "juin": 6,
        "juillet": 7,
        "aout": 8,
        "septembre": 9,
        "octobre": 10,
        "novembre": 11,
        "decembre": 12,
    }

    for month_name, month_number in months.items():

        pattern = rf"\b{month_name}\s+(20\d{{2}})\b"
        match = re.search(pattern, question)

        if match:
            year = int(match.group(1))

            period_start = datetime(
                year, month_number, 1,
                tzinfo=timezone.utc
            )

            if month_number == 12:
                period_end = datetime(
                    year + 1, 1, 1,
                    tzinfo=timezone.utc
                )
            else:
                period_end = datetime(
                    year, month_number + 1, 1,
                    tzinfo=timezone.utc
                )

            return period_start, period_end

    return None, None


def is_free_event(event):
    conditions = normalize_text(
        event.get("conditions_fr", "")
    )

    if not conditions:
        return False

    # Si un tarif payant est mentionné, on exclut l'événement
    paid_indicators = [
        "plein tarif",
        "tarif reduit",
        "tarif adulte",
        "tarif enfant",
        "payant",
    ]

    if any(indicator in conditions for indicator in paid_indicators):
        return False

    # Détection d'un prix en euros
    if re.search(r"\d+(?:[.,]\d+)?\s*€", conditions):
        return False

    # Recherche d'une indication explicite de gratuité
    free_keywords = [
        "gratuit",
        "gratuite",
        "entree libre",
        "acces libre",
        "sans frais",
    ]

    return any(keyword in conditions for keyword in free_keywords)


def is_for_children(event):

    age_min = event.get("age_min")
    age_max = event.get("age_max")

    # Vérification des âges renseignés
    if age_min is not None and age_min >= 18:
        return False

    if age_max is not None and age_max <= 17:
        return True

    # Analyse du titre et de la description
    text = normalize_text(
        event.get("title", "") + " "
        + event.get("description", "")
    )

    # Expressions indiquant un public jeune
    children_keywords = [
        "pour les enfants",
        "pour enfant",
        "jeune public",
        "spectacle enfant",
        "spectacle pour enfants",
        "a partir de 2 ans",
        "a partir de 3 ans",
        "a partir de 4 ans",
        "a partir de 5 ans",
        "a partir de 6 ans",
    ]

    return any(
        keyword in text
        for keyword in children_keywords
    )

# ============================================================
# RECHERCHE DES ÉVÉNEMENTS
# ============================================================

def is_follow_up_question(question):
    question = normalize_text(question)

    follow_up_starters = [
        "et ",
        "aussi ",
        "plutot ",
        "sinon ",
        "dans ce cas "
    ]

    return any(
        question.startswith(starter)
        for starter in follow_up_starters
    )


def retrieve_events(question, history=None, top_k=5):

    now = datetime.now(timezone.utc)

    # Reconstituer la recherche avec le contexte des questions précédentes.
    if history and is_follow_up_question(question):

        previous_questions = [
            user_message for user_message, _ in history
        ]

        # Retrouver la dernière question qui introduisait un sujet complet.
        base_index = len(previous_questions) - 1

        while (
            base_index > 0
            and is_follow_up_question(previous_questions[base_index])
        ):
            base_index -= 1

        base_question = previous_questions[base_index]

        # Récupérer les questions de suivi depuis ce sujet.
        follow_up_questions = (
            previous_questions[base_index + 1:] + [question]
        )

        # Retirer le critère de public de la question initiale.
        base_question = re.sub(
            r"\bpour\s+les?\s+(enfants?|adultes?|jeune\s+public)\b",
            " ",
            base_question,
            flags=re.IGNORECASE
        )

        base_question = re.sub(
            r"\s+",
            " ",
            base_question
        ).strip()

        context_parts = [base_question]

        # Retenir le dernier public demandé.
        requested_audience = None

        for follow_up in follow_up_questions:

            normalized_follow_up = normalize_text(follow_up)

            if "enfant" in normalized_follow_up:
                requested_audience = "enfants"

            elif "adulte" in normalized_follow_up:
                requested_audience = "adultes"

            # Éviter de conserver les anciens critères de public.
            cleaned_follow_up = re.sub(
                r"\bet\s+pour\s+les?\s+(enfants?|adultes?|jeune\s+public)\b",
                " ",
                follow_up,
                flags=re.IGNORECASE
            )

            cleaned_follow_up = re.sub(
                r"\s+",
                " ",
                cleaned_follow_up
            ).strip()

            if cleaned_follow_up:
                context_parts.append(cleaned_follow_up)

        if requested_audience:
            context_parts.append(f"pour {requested_audience}")

        retrieval_query = " ".join(context_parts)

    else:
        retrieval_query = question

    # Recherche élargie pour compenser les événements passés
    # qui peuvent occuper les premières positions FAISS.
    # Séparer le thème de recherche de la localisation.
    # Détection de la ville et du département.
    city = extract_city(retrieval_query, metadata)
    department_code = extract_department_code(retrieval_query)

    # Suppression de la localisation pour la recherche sémantique.
    semantic_query = remove_location_from_query(
        retrieval_query,
        city
    )

    print("QUESTION DE RECHERCHE :", retrieval_query)
    print("VILLE DÉTECTÉE :", city)
    print("DÉPARTEMENT DÉTECTÉ :", department_code)
    print("REQUÊTE SÉMANTIQUE :", semantic_query)

    # Si une localisation est précisée, parcourir tout l'index
    # pour ne pas éliminer les événements de cette zone trop tôt.
    if city or department_code:
        candidate_count = index.ntotal
    else:
        candidate_count = min(top_k * 50, index.ntotal)

    results = search_events(
        semantic_query,
        model,
        index,
        metadata,
        top_k=candidate_count
    )

    # Par défaut, on recherche des événements à venir.
    # Les recherches historiques conservent les événements passés.
    period_start, period_end = extract_period(retrieval_query)

    historical_search = (
        is_past_search(retrieval_query)
        or (period_start is not None and period_start < now)
    )

    filtered_events = []

    if city:
        print(f"Filtrage géographique : ville de {city}")

    elif department_code:
        print(f"Filtrage géographique : département {department_code}")
        

    for event in results:

        # Filtrage géographique.
        # Si une ville est détectée, elle est prioritaire
        # sur le département.

        if city:

            event_city = normalize_text(
                event.get("location_city", "")
            )

            if event_city != city:
                continue

        elif department_code:

            postcode = str(
                event.get("location_postalcode") or ""
            )

            postcode = re.sub(r"\D", "", postcode)

            if not postcode.startswith(department_code):

                if department_code == "75":
                    event_city = normalize_text(
                        event.get("location_city", "")
                    )

                    if event_city != "paris":
                        continue

                else:
                    continue

        date_start = parse_event_date(
            event.get("date_start") or event.get("firstdate_begin")
        )

        date_end = parse_event_date(
            event.get("date_end") or event.get("lastdate_end")
        )

        # Filtrage selon la période demandée
        if period_start is not None and period_end is not None:

            if date_start is None or date_end is None:
                continue

            if date_start >= period_end or date_end < period_start:
                continue

        # Sans période précise, on conserve le comportement actuel
        elif not historical_search:

            if date_end is None or date_end < now:
                continue

        # Filtrage des événements gratuits
        if "gratuit" in normalize_text(retrieval_query):
            if not is_free_event(event):
                continue

        # Filtrage du public ciblé
        normalized_query = normalize_text(retrieval_query)

        if "enfant" in normalized_query:
            if not is_for_children(event):
                continue

        elif "adulte" in normalized_query:
            if is_for_children(event):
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

        description = event.get("description") or "Non renseignée"

        # Informations tarifaires
        conditions = event.get("conditions_fr")

        if not conditions or conditions == "0":
            conditions = "Non renseignées"

        # Mode de participation
        attendance = event.get("attendancemode") or "Non renseigné"

        # Âges
        age_min = event.get("age_min")
        age_max = event.get("age_max")

        if age_min is not None and age_max is not None:
            age = f"De {int(age_min)} à {int(age_max)} ans"

        elif age_min is not None:
            age = f"À partir de {int(age_min)} ans"

        elif age_max is not None:
            age = f"Jusqu'à {int(age_max)} ans"

        else:
            age = "Non renseigné"

        # Informations de réservation
        registration = event.get("registration") or []
        registration_info = []

        for item in registration:

            if isinstance(item, dict) and item.get("value"):

                registration_info.append(
                    f"{item.get('type', 'contact')} : {item['value']}"
                )

        if registration_info:
            registration_text = "\n".join(registration_info)
        else:
            registration_text = "Aucune information renseignée"

        # Accessibilité
        accessibility = event.get("accessibility_label_fr")

        if isinstance(accessibility, list):
            accessibility = ", ".join(accessibility)

        if not accessibility:
            accessibility = "Non renseignée"

        location_access = (
            event.get("location_access_fr")
            or "Non renseigné"
        )

        # Occurrences
        occurrence_lines = []

        for occurrence in event.get("occurrences", []):
            date_start = format_event_datetime(occurrence.get("date_start"))
            date_end = format_event_datetime(occurrence.get("date_end"))

            occurrence_lines.append(
                f"- Début : {date_start} "
                f"| Fin : {date_end} "
                f"| URL : {occurrence.get('canonicalurl', 'Non renseignée')}"
            )

        occurrences_text = "\n".join(occurrence_lines)

        context.append(
            f"""
                Événement {i}

                Titre : {event.get('title', 'Non renseigné')}
                Description : {description}

                Lieu : {event.get('location', 'Non renseigné')}

                Tarifs et conditions : {conditions}
                Mode de participation : {attendance}
                Âge : {age}

                Informations de réservation et de contact :
                {registration_text}

                Accessibilité : {accessibility}
                Informations d'accès : {location_access}

                Occurrences disponibles :
                {occurrences_text}

                Lien de l'événement : {event.get('canonicalurl', 'Non renseigné')}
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
