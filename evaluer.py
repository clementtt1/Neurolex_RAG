import argparse
import csv

import httpx

from config import API_URL

HORS_CORPUS = "Quel était le prix du pain à Tokyo en 1850 ?"

ap = argparse.ArgumentParser()
ap.add_argument("--k", type=int, default=4)
a = ap.parse_args()

with open("questions_attendues.csv", encoding="utf-8", newline="") as f:
    lignes = list(csv.DictReader(f))

resultats, ok = [], 0
for l in lignes:
    r = httpx.post(f"{API_URL}/chat", json={"question": l["question"], "k": a.k}, timeout=600)
    r.raise_for_status()
    rep = r.json()
    texte = rep["reponse"].lower()
    sources = [s["source"].lower() for s in rep["sources"]]
    mots = [m.strip().lower() for m in l["mots_cles"].split("|") if m.strip()]
    attendues = [s.strip().lower() for s in l["source_attendue"].split("|") if s.strip()]
    rep_ok = any(m in texte for m in mots)
    src_ok = any(s in src for s in attendues for src in sources)
    reussi = rep_ok and src_ok
    ok += reussi
    verdict = "OK" if reussi else "ECHEC"
    print(f"{l['id']:>2}. {verdict:<6} {l['question']}\n    -> {rep['reponse'][:200]!r}\n"
          f"    sources : {', '.join(sorted(set(sources))) or 'aucune'}")
    resultats.append({**l, "reponse": rep["reponse"], "sources_trouvees": " | ".join(sorted(set(sources))),
                      "reponse_ok": rep_ok, "source_ok": src_ok, "verdict": verdict})

r = httpx.post(f"{API_URL}/chat", json={"question": HORS_CORPUS, "k": a.k}, timeout=600)
print(f"\nQuestion hors corpus : {r.json()['reponse'][:200]!r} (attendu : je ne sais pas)")
print(f"\nRésultat : {ok}/{len(lignes)}")

with open("evaluation.csv", "w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(resultats[0].keys()))
    w.writeheader()
    w.writerows(resultats)
