import json
from collections import Counter

import httpx
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from config import CHUNKS, EMBED_MODEL, LLM, MIN_SCORE, OLLAMA_URL, VECTORS
from embeddings import embed_query

app = FastAPI(title="NeuroLex RAG")


class Question(BaseModel):
    question: str
    k: int = 4


class IndexRequest(BaseModel):
    reconstruire: bool = False


base = {"chunks": [], "vecteurs": None}


def charger():
    if not VECTORS.exists() or not CHUNKS.exists():
        raise HTTPException(400, "vectors.npy ou chunks.json introuvable : lancez chunk_embed.py")
    vecteurs = np.load(VECTORS)
    chunks = json.loads(CHUNKS.read_text(encoding="utf-8"))
    if len(chunks) != len(vecteurs):
        raise HTTPException(400, "chunks.json et vectors.npy ne correspondent pas : relancez chunk_embed.py")
    base["chunks"], base["vecteurs"] = chunks, vecteurs


def pret():
    if base["vecteurs"] is None:
        charger()


@app.get("/health")
def health():
    return {"statut": "ok", "modele_embedding": EMBED_MODEL, "llm": LLM}


@app.post("/index")
def index(req: IndexRequest = IndexRequest()):
    if req.reconstruire:
        from chunk_embed import construire
        construire()
    charger()
    return {"passages_indexes": len(base["chunks"])}


@app.get("/stats")
def stats():
    try:
        pret()
    except HTTPException:
        return {"passages": 0, "documents": 0, "par_format": {}, "modele_embedding": EMBED_MODEL}
    formats = {c["source"]: c["format"] for c in base["chunks"]}
    return {"passages": len(base["chunks"]), "documents": len(formats),
            "par_format": dict(Counter(formats.values())), "modele_embedding": EMBED_MODEL}


def search(q: Question):
    pret()
    if not base["chunks"]:
        raise HTTPException(409, "La base est vide : lancez chunk_embed.py")
    scores = base["vecteurs"] @ embed_query(q.question)
    meilleurs = np.argsort(-scores)[:min(max(q.k, 1), len(scores))]
    return [{"id": base["chunks"][i]["id"], "score": round(float(scores[i]), 4),
             "source": base["chunks"][i]["source"], "format": base["chunks"][i]["format"],
             "page": base["chunks"][i]["page"], "texte": base["chunks"][i]["texte"]}
            for i in meilleurs]


@app.post("/search")
def search_route(q: Question):
    return {"passages": search(q)}


SYSTEM = ("À partir uniquement du contexte fourni, réponds précisément à la question, en français. "
          "N'utilise aucune connaissance extérieure et ne complète jamais une liste de mémoire : "
          "si le contexte ne donne qu'une partie de la réponse, dis clairement ce qui manque. "
          "Si la réponse n'y est pas, réponds : « Je ne sais pas d'après les documents. » "
          "Cite les passages utilisés entre crochets, par exemple [2].")


def build_prompt(question, passages):
    blocs = []
    for i, p in enumerate(passages, 1):
        page = f", p. {p['page']}" if p.get("page") else ""
        blocs.append(f"[{i}] ({p['source']}{page})\n{p['texte']}")
    return "Contexte :\n" + "\n\n".join(blocs) + f"\n\nQuestion : {question}"


@app.post("/chat")
def chat(q: Question):
    passages = [p for p in search(q) if p["score"] >= MIN_SCORE]
    if not passages:
        return {"reponse": "Je ne sais pas d'après les documents.", "sources": []}
    try:
        r = httpx.post(OLLAMA_URL, timeout=300, json={
            "model": LLM, "stream": False, "options": {"temperature": 0},
            "messages": [{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": build_prompt(q.question, passages)}]})
        r.raise_for_status()
    except httpx.HTTPError as e:
        raise HTTPException(503, f"Ollama ne répond pas ({e}). Lancez « ollama serve » et « ollama pull {LLM} ».")
    return {"reponse": r.json()["message"]["content"], "sources": passages}