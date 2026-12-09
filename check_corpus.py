import csv
from collections import Counter
from pathlib import Path

RAW = Path("data/raw")
FORMATS = {"pdf", "html", "docx", "txt"}
MIN_DOCS = 20

with open("sources.csv", encoding="utf-8", newline="") as f:
    lignes = list(csv.DictReader(f))

presents = {p.name for p in RAW.iterdir() if p.is_file() and not p.name.startswith(("~$", "."))} if RAW.exists() else set()
listes = {l["fichier"] for l in lignes}
problemes = []

for nom in sorted(listes - presents):
    problemes.append(f"listé dans sources.csv mais absent de data/raw : {nom}")
for nom in sorted(presents - listes):
    problemes.append(f"présent dans data/raw mais absent de sources.csv : {nom}")
for l in lignes:
    chemin = RAW / l["fichier"]
    if chemin.exists() and chemin.stat().st_size == 0:
        problemes.append(f"fichier vide : {l['fichier']}")
    if not l["url"]:
        problemes.append(f"url manquante : {l['fichier']}")
    if l["licence"].strip().lower() == "à vérifier":
        problemes.append(f"licence à vérifier : {l['fichier']}")

formats = Counter(Path(n).suffix.lstrip(".").lower() for n in presents)
print(f"{len(presents)} documents dans data/raw (minimum {MIN_DOCS})")
print("formats :", dict(formats))
if len(presents) < MIN_DOCS:
    problemes.append(f"il manque {MIN_DOCS - len(presents)} document(s)")
if FORMATS - set(formats):
    problemes.append("format(s) manquant(s) : " + ", ".join(sorted(FORMATS - set(formats))))

q = Path("questions.md")
if q.exists():
    nb = sum(1 for l in q.read_text(encoding="utf-8").splitlines() if l.strip()[:1].isdigit())
    print(f"{nb} questions de validation (10 attendues)")
    if nb < 10:
        problemes.append("moins de 10 questions dans questions.md")
else:
    problemes.append("questions.md est absent")

print()
if problemes:
    print(f"{len(problemes)} point(s) à traiter :")
    for p in problemes:
        print(" -", p)
else:
    print("corpus conforme")
