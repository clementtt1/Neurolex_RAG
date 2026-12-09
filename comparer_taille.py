import argparse
import csv

import numpy as np

from chunk_embed import construire_passages
from embeddings import embed

CONFIGS = [("taille", 300, 50), ("taille", 500, 100), ("taille", 1000, 150),
           ("paragraphes", 500, 100), ("paragraphes", 1000, 150), ("titres", 500, 100)]

ap = argparse.ArgumentParser()
ap.add_argument("--k", type=int, default=4)
a = ap.parse_args()

with open("questions_attendues.csv", encoding="utf-8", newline="") as f:
    questions = list(csv.DictReader(f))
cibles = [(l["question"], [m.strip().lower() for m in l["mots_cles"].split("|") if m.strip()]) for l in questions]
vq = embed([q for q, _ in cibles], role="query")

print(f"{'stratégie':<12}{'taille':>7}{'chevauch.':>10}{'passages':>10}{'long. moy.':>11}{'score top-1':>12}{'trouvés':>9}")
for strategie, size, overlap in CONFIGS:
    chunks = construire_passages(strategie, size, overlap)
    if not chunks:
        continue
    vecs = embed([c["texte"] for c in chunks])
    sims = vq @ vecs.T
    trouves = 0
    for i, (q, mots) in enumerate(cibles):
        top = np.argsort(-sims[i])[:a.k]
        trouves += any(m in chunks[j]["texte"].lower() for j in top for m in mots)
    lmoy = int(np.mean([len(c["texte"]) for c in chunks]))
    print(f"{strategie:<12}{size:>7}{overlap:>10}{len(chunks):>10}{lmoy:>11}{sims.max(axis=1).mean():>12.3f}"
          f"{trouves:>6}/{len(cibles)}", flush=True)
