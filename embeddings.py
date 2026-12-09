import os
import re
import zlib

import numpy as np

from config import EMBED_MODEL

_model = None


def _faux_embedding(textes):
    out = np.zeros((len(textes), 384), dtype="float32")
    for i, t in enumerate(textes):
        for mot in re.findall(r"\w+", t.lower()):
            out[i, zlib.crc32(mot.encode()) % 384] += 1.0
    norme = np.linalg.norm(out, axis=1, keepdims=True)
    norme[norme == 0] = 1.0
    return out / norme


def embed(textes, role="passage", progress=False):
    if os.environ.get("NEUROLEX_FAKE_EMBED") == "1":
        return _faux_embedding(textes)
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer(EMBED_MODEL)
    prefixe = ""
    if "e5" in EMBED_MODEL.lower():
        prefixe = "query: " if role == "query" else "passage: "
    vecs = _model.encode([prefixe + t for t in textes], batch_size=32,
                         normalize_embeddings=True, show_progress_bar=progress)
    return np.asarray(vecs, dtype="float32")


def embed_query(question):
    return embed([question], role="query")[0]
