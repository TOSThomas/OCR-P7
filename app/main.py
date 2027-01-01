from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from scripts.chatbot import chatbot as ask_chatbot
from scripts.chatbot import index, metadata
from scripts.preprocessing import recuperer_agenda, nettoyer_df
from scripts.chunk import create_chunks
from scripts.embedding import generate_embeddings
from scripts.faiss import create_faiss_index

import scripts.chatbot as chatbot_module

app = FastAPI(
    title="API OCR P7",
    description="API permettant d'interroger un chatbot RAG sur les événements à Paris",
    version="5.3.0"
)


class QuestionRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=1,
        max_length=1000,
        description="Question à poser au chatbot"
    )


@app.post("/ask")
def ask(request: QuestionRequest):

    try:
        answer, events = ask_chatbot(request.question)
        formatted_events = []

        for event in events:
            formatted_events.append({
                "title": event.get("title"),
                "description": event.get("description"),
                "date_start": (event.get("date_start") or event.get("firstdate_begin")),
                "date_end": (event.get("date_end") or event.get("lastdate_end")),
                "location": event.get("location"),
                "conditions": event.get("conditions_fr"),
                "url": event.get("canonicalurl"),
            })

        return {
            "question": request.question,
            "answer": answer,
            "events": formatted_events
        }

    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))


@app.get("/health")
def health():
    return {
        "status": "OK",
        "message": "L'API fonctionne"
    }


@app.get("/metadata")
def get_metadata():

    unique_events = set()

    for item in metadata:
        if item.get("uid"):
            unique_events.add(item["uid"])

    return {
        "city": "Paris",
        "total_chunks": index.ntotal,
        "total_events": len(unique_events),
        "embedding_model": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        "llm_model": "gemini-3.5-flash-lite"
    }


@app.post("/rebuild")
def rebuild():

    try:
        df = nettoyer_df(recuperer_agenda())

        if df.empty:
            raise HTTPException(status_code=500, detail="Aucun événement")

        chunks = create_chunks(df)

        if chunks.empty:
            raise HTTPException(status_code=500, detail="Aucun chunk créé")

        embeddings = generate_embeddings(chunks["text"].tolist())
        create_faiss_index(embeddings, chunks, output_dir="models")
        chatbot_module.reload_index()

        return {
            "status": "success",
            "message": "Base d'événements reconstruite avec succès",
            "total_events": len(df),
            "total_chunks": len(chunks),
            "total_vectors": chatbot_module.index.ntotal
        }

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(status_code=500, detail=f"Erreur lors de la reconstruction : {str(error)}")