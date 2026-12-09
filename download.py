import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote, unquote
from urllib.request import Request, urlopen

RAW = Path("data/raw")
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
                         "Chrome/124.0 Safari/537.36",
           "Accept-Language": "fr-FR,fr;q=0.9,en;q=0.4"}
WIKI_HEADERS = {"User-Agent": "NeuroLexTP/1.0 (projet universitaire M1 Informatique)"}
ERREURS_PAGE = ("site en maintenance", "accès temporairement suspendu", "just a moment",
                "access denied", "enable javascript and cookies", "service unavailable")
HAL = re.compile(r"^https://(?:[\w-]+\.)*(?:hal\.science|hal\.inrae\.fr)/(?:hal|dumas|tel)-\d+(?:v\d+)?/?$")


def telecharger(url, headers=HEADERS, timeout=60):
    erreur = "erreur inconnue"
    for essai in range(1, 4):
        try:
            with urlopen(Request(url, headers=headers), timeout=timeout) as r:
                return r.read(), None
        except HTTPError as e:
            erreur = f"HTTP {e.code} {e.reason}"
            if e.code in (401, 404, 410):
                break
        except URLError as e:
            erreur = str(e.reason)
        except OSError as e:
            erreur = str(e)
        time.sleep(2 * essai)
    return None, erreur


def probleme(fichier, donnees):
    ext = Path(fichier).suffix.lower()
    if ext == ".pdf" and donnees[:5] != b"%PDF-":
        return "ce n'est pas un PDF"
    if ext == ".html":
        debut = donnees[:6000].decode("utf-8", errors="ignore").lower()
        if len(donnees) < 3000 or any(m in debut for m in ERREURS_PAGE):
            return "page vide, bloquée ou en erreur"
    if ext == ".txt" and len(donnees) < 500:
        return "texte trop court"
    return None


def wikipedia_texte(titre):
    url = ("https://fr.wikipedia.org/w/api.php?action=query&prop=extracts&explaintext=1&redirects=1"
           "&format=json&titles=" + quote(titre))
    donnees, erreur = telecharger(url, WIKI_HEADERS)
    if erreur:
        return None, erreur
    page = next(iter(json.loads(donnees)["query"]["pages"].values()))
    texte = page.get("extract", "")
    return (texte, None) if len(texte) > 500 else (None, "page introuvable ou vide")


def ecrire_docx(titre, texte, url, chemin):
    from docx import Document
    doc = Document()
    doc.add_heading(titre, 0)
    for ligne in texte.splitlines():
        ligne = ligne.strip()
        if not ligne:
            continue
        m = re.match(r"^(={2,6})\s*(.*?)\s*\1$", ligne)
        if m:
            doc.add_heading(m.group(2), level=min(len(m.group(1)) - 1, 4))
        else:
            doc.add_paragraph(ligne)
    doc.add_paragraph(f"Source : {url} (Wikipédia, CC BY-SA 4.0)")
    doc.save(chemin)


def traiter(ligne, force):
    fichier, url = ligne["fichier"], ligne["url"]
    dest = RAW / fichier
    ext = dest.suffix.lower()
    if not url.startswith("http"):
        return "echec", "pas d'URL"
    if dest.exists() and dest.stat().st_size > 0 and not force:
        return "deja", ""

    if "wikipedia.org/wiki/" in url:
        titre = unquote(url.split("/wiki/", 1)[1]).replace("_", " ")
        if ext == ".html":
            donnees, erreur = telecharger("https://fr.wikipedia.org/api/rest_v1/page/html/"
                                          + quote(titre.replace(" ", "_")), WIKI_HEADERS)
        else:
            texte, erreur = wikipedia_texte(titre)
            if not erreur and ext == ".txt":
                dest.write_text(texte, encoding="utf-8")
                return "ok", ""
            if not erreur and ext == ".docx":
                ecrire_docx(titre, texte, url, dest)
                return "ok", ""
            if not erreur:
                return "echec", f"extension non gérée : {ext}"
    else:
        if ext == ".pdf" and HAL.match(url):
            url = url.rstrip("/") + "/document"
        donnees, erreur = telecharger(url, timeout=180 if ext == ".pdf" else 60)

    if erreur:
        return "echec", erreur
    if (p := probleme(fichier, donnees)):
        return "echec", p
    dest.write_bytes(donnees)
    return "ok", ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="retélécharger même si le fichier existe")
    a = ap.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    with open("sources.csv", encoding="utf-8", newline="") as f:
        lignes = list(csv.DictReader(f))
    bilan = {"ok": 0, "deja": 0, "echec": 0}
    echecs = []
    for i, l in enumerate(lignes, 1):
        statut, msg = traiter(l, a.force)
        bilan[statut] += 1
        print(f"[{i}/{len(lignes)}] {statut} {l['fichier']} {msg}", flush=True)
        if statut == "echec":
            echecs.append(l)
        if statut == "ok" and "wikipedia" not in l["url"]:
            time.sleep(1)
    print(f"\n{bilan['ok']} téléchargés, {bilan['deja']} déjà présents, {bilan['echec']} échecs")
    for l in echecs:
        print(f"à télécharger à la main dans data/raw : {l['fichier']} ({l['url']})")


if __name__ == "__main__":
    sys.exit(main())
