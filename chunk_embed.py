import argparse
import json
import re

import numpy as np

from config import (CHUNK_OVERLAP, CHUNK_SIZE, CHUNKS, CLEAN, EMBED_MODEL, MIN_CHUNK,
                    STRATEGIE, VECTORS)


def chunk_text(texte, size=500, overlap=100):
    texte = texte.strip()
    if not texte:
        return []
    if overlap >= size:
        raise ValueError("overlap doit être plus petit que size")
    chunks, debut, n = [], 0, len(texte)
    while debut < n:
        fin = min(debut + size, n)
        if fin < n:
            fenetre = texte[debut:fin]
            coupe = max(fenetre.rfind(". "), fenetre.rfind("! "), fenetre.rfind("? "), fenetre.rfind("\n"))
            if coupe > size * 0.5:
                fin = debut + coupe + 1
            else:
                espace = fenetre.rfind(" ")
                if espace > size * 0.5:
                    fin = debut + espace
        morceau = texte[debut:fin].strip()
        if morceau:
            chunks.append(morceau)
        if fin >= n:
            break
        debut = max(fin - overlap, debut + 1)
        if texte[debut - 1] != " ":
            suivant = texte.find(" ", debut)
            if suivant != -1 and suivant - debut < overlap:
                debut = suivant + 1
    return chunks


def par_paragraphes(texte, size=400, overlap=0):
    chunks, courant = [], ""
    for para in re.split(r"\n\s*\n", texte):
        para = para.strip()
        if not para:
            continue
        if len(para) > size:
            if courant:
                chunks.append(courant)
                courant = ""
            chunks.extend(chunk_text(para, size, overlap or size // 5))
        elif courant and len(courant) + len(para) + 2 > size:
            chunks.append(courant)
            courant = para
        else:
            courant = f"{courant}\n\n{para}" if courant else para
    if courant:
        chunks.append(courant)
    return chunks


def par_titres(texte, size=1000, overlap=100):
    sections, titre, corps = [], "", []
    for ligne in texte.splitlines():
        m = re.match(r"^(?:#{1,3}\s+(.*)|={2,4}\s*(.*?)\s*={2,4})\s*$", ligne.strip())
        if m:
            if corps:
                sections.append((titre, " ".join(corps)))
            titre, corps = (m.group(1) or m.group(2) or "").strip(), []
        elif ligne.strip():
            corps.append(ligne.strip())
    if corps:
        sections.append((titre, " ".join(corps)))
    chunks = []
    for t, contenu in sections:
        morceaux = [contenu] if len(contenu) <= size else chunk_text(contenu, size, overlap)
        chunks.extend(f"{t} : {m}" if t else m for m in morceaux)
    return chunks


def decouper(texte, strategie=STRATEGIE, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    if strategie == "taille":
        return chunk_text(texte, size, overlap)
    if strategie == "paragraphes":
        return par_paragraphes(texte, size, overlap)
    if strategie == "titres":
        return par_titres(texte, size * 2, overlap)
    raise ValueError(f"stratégie inconnue : {strategie}")


def passages_du_document(doc, strategie=STRATEGIE, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    if doc.get("pages"):
        sortie = [(t, p["page"]) for p in doc["pages"] for t in decouper(p["texte"], strategie, size, overlap)]
    else:
        sortie = [(t, 0) for t in decouper(doc["texte"], strategie, size, overlap)]
    return [(t, p) for t, p in sortie if len(t) >= MIN_CHUNK]


def construire_passages(strategie=STRATEGIE, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    chunks = []
    for f in sorted(CLEAN.glob("*.json")):
        doc = json.loads(f.read_text(encoding="utf-8"))
        for i, (texte, page) in enumerate(passages_du_document(doc, strategie, size, overlap)):
            chunks.append({"id": f"{f.stem}-{i}", "source": doc["source"], "format": doc["format"], "page": page, "texte": texte})
    return chunks


def construire(strategie=STRATEGIE, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    from embeddings import embed
    chunks = construire_passages(strategie, size, overlap)
    if not chunks:
        raise SystemExit(f"Aucun passage : lancez d'abord parse.py ({CLEAN} est vide)")
    print(f"{len(chunks)} passages, vectorisation avec {EMBED_MODEL}...", flush=True)
    vecteurs = embed([c["texte"] for c in chunks], progress=True)
    VECTORS.parent.mkdir(parents=True, exist_ok=True)
    np.save(VECTORS, vecteurs)
    CHUNKS.write_text(json.dumps(chunks, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Écrit : {VECTORS} {vecteurs.shape} et {CHUNKS}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--strategie", default=STRATEGIE, choices=["taille", "paragraphes", "titres"])
    ap.add_argument("--size", type=int, default=CHUNK_SIZE)
    ap.add_argument("--overlap", type=int, default=CHUNK_OVERLAP)
    a = ap.parse_args()
    construire(a.strategie, a.size, a.overlap)
