import json
import re
import sys
from collections import Counter
from datetime import date
from pathlib import Path

from config import CLEAN, MAX_PDF_PAGES, RAW


def clean(t):
    t = t.replace("­", "")
    t = re.sub(r"(\w)-\n(\w)", r"\1\2", t)
    t = re.sub(r"\.{4,}", " ", t)
    t = re.sub(r"^[-–\s]*\d+[-–\s]*$", "", t, flags=re.M)
    t = re.sub(r"(?<!\n)\n(?!\n)", " ", t)
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


def un_paragraphe_par_ligne(texte):
    return "\n\n".join(l.strip() for l in texte.splitlines() if l.strip())


def read_pdf(path):
    import pdfplumber
    with open(path, "rb") as f:
        if f.read(5) != b"%PDF-":
            raise ValueError("ce fichier n'est pas un vrai PDF")
    pages_lignes = []
    with pdfplumber.open(path) as pdf:
        for i, page in enumerate(pdf.pages):
            if i >= MAX_PDF_PAGES:
                break
            pages_lignes.append((page.extract_text() or "").splitlines())
            page.flush_cache()

    def cle(ligne):
        return re.sub(r"\d+", "#", ligne.strip())

    def bords(lignes):
        utiles = [l for l in lignes if l.strip()]
        return utiles[:2] + utiles[-2:]

    compte = Counter(cle(l) for lignes in pages_lignes for l in set(bords(lignes)))
    seuil = max(2, len(pages_lignes) / 2)
    pages = []
    for num, lignes in enumerate(pages_lignes, 1):
        b = set(bords(lignes))
        gardees = [l for l in lignes if not (l in b and compte[cle(l)] >= seuil)]
        texte = clean("\n".join(gardees))
        if texte:
            pages.append((num, texte))
    return pages


def read_html(path):
    import trafilatura
    html = path.read_text(encoding="utf-8", errors="ignore")
    texte = trafilatura.extract(html, include_comments=False) or ""
    if len(texte) < 500:
        texte = trafilatura.extract(html, include_comments=False, favor_recall=True) or texte
    return un_paragraphe_par_ligne(texte)


def read_docx(path):
    from docx import Document
    return "\n\n".join(p.text for p in Document(path).paragraphs if p.text.strip())


def read_txt(path):
    texte = path.read_text(encoding="utf-8", errors="ignore")
    lignes = [l for l in texte.splitlines() if l.strip()]
    if lignes and sum(len(l) for l in lignes) / len(lignes) > 100:
        texte = un_paragraphe_par_ligne(texte)
    return texte


def parse_document(path):
    ext = path.suffix.lower()
    doc = {"source": path.name, "format": ext[1:], "date_traitement": date.today().isoformat()}
    if ext == ".pdf":
        pages = read_pdf(path)
        doc["pages"] = [{"page": n, "texte": t} for n, t in pages]
        texte = "\n\n".join(t for _, t in pages)
    elif ext == ".html":
        texte = clean(read_html(path))
    elif ext == ".docx":
        texte = clean(read_docx(path))
    elif ext == ".txt":
        texte = clean(read_txt(path))
    else:
        raise ValueError(f"format non géré : {ext}")
    doc["nb_caracteres"] = len(texte)
    doc["texte"] = texte
    return doc


def main():
    CLEAN.mkdir(parents=True, exist_ok=True)
    formats = {".pdf", ".html", ".docx", ".txt"}
    fichiers = sorted(p for p in RAW.iterdir()
                      if p.suffix.lower() in formats and not p.name.startswith(("~$", ".")))
    if not fichiers:
        sys.exit(f"Aucun document dans {RAW}, lancez d'abord download.py")
    nb_ok = 0
    for i, f in enumerate(fichiers, 1):
        print(f"[{i}/{len(fichiers)}] {f.name}", flush=True)
        try:
            doc = parse_document(f)
        except Exception as e:
            print(f"   erreur : {e}")
            continue
        if doc["nb_caracteres"] < 500:
            print(f"   attention : seulement {doc['nb_caracteres']} caractères")
        (CLEAN / f"{f.stem}.json").write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
        nb_ok += 1
    print(f"{nb_ok}/{len(fichiers)} documents écrits dans {CLEAN}")


if __name__ == "__main__":
    main()
