import json
import os
import tempfile

os.environ["NEUROLEX_DATA"] = tempfile.mkdtemp()
os.environ["NEUROLEX_FAKE_EMBED"] = "1"

import numpy as np
import pytest

from chunk_embed import chunk_text, par_paragraphes, par_titres, passages_du_document
from embeddings import embed
from parse import clean


def test_clean_cesure():
    assert clean("pho-\ntovoltaïque") == "photovoltaïque"


def test_clean_espaces_multiples():
    assert clean("20   GW") == "20 GW"


def test_clean_numero_de_page():
    assert clean("fin.\n\n12\n\nsuite") == "fin.\n\nsuite"


def test_clean_points_de_suite():
    assert "...." not in clean("Introduction ........ 5")


def test_chunk_taille_et_chevauchement():
    chunks = chunk_text("Phrase numéro un. " * 60, size=200, overlap=50)
    assert len(chunks) > 1
    assert all(len(c) <= 200 for c in chunks)
    assert chunks[1].split()[0] in chunks[0]


def test_chunk_texte_vide():
    assert chunk_text("") == []


def test_chunk_overlap_trop_grand():
    with pytest.raises(ValueError):
        chunk_text("abc", size=10, overlap=10)


def test_chunk_texte_sans_espace():
    assert all(len(c) <= 50 for c in chunk_text("x" * 500, size=50, overlap=10))


def test_paragraphes():
    court = "Un paragraphe court.\n\nUn autre paragraphe court."
    assert par_paragraphes(court, size=200) == [court]
    assert all(len(c) <= 100 for c in par_paragraphes("Mot " * 300, size=100))


def test_titres():
    assert par_titres("# A\n\ntexte a\n\n# B\n\ntexte b") == ["A : texte a", "B : texte b"]
    assert par_titres("== Histoire ==\nTexte x\n== Usage ==\nTexte y") == ["Histoire : Texte x", "Usage : Texte y"]


def test_pdf_garde_le_numero_de_page():
    doc = {"texte": "", "pages": [{"page": 3, "texte": "Un texte de page assez long pour être gardé comme passage."}]}
    assert passages_du_document(doc, "taille", 500, 50) == [
        ("Un texte de page assez long pour être gardé comme passage.", 3)]


def test_embeddings_normalises():
    v = embed(["agriculture biologique", "agroécologie"])
    assert v.shape == (2, 384)
    assert np.allclose(np.linalg.norm(v, axis=1), 1.0)


def test_top_mots(tmp_path, monkeypatch):
    import analyse
    (tmp_path / "a.json").write_text(json.dumps({"source": "a.txt", "format": "txt", "nb_caracteres": 40,
                                                 "texte": "agroécologie agroécologie dans les sols avec sols"}),
                                     encoding="utf-8")
    monkeypatch.setattr(analyse, "CLEAN", tmp_path)
    df = analyse.top_mots(3)
    assert df.iloc[0]["mot"] == "agroécologie" and "dans" not in set(df["mot"])


@pytest.fixture(scope="module")
def client():
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    import config
    textes = ["L'agriculture biologique couvre dix pour cent de la surface agricole utile.",
              "L'agroécologie s'appuie sur les régulations naturelles des agroécosystèmes.",
              "Le plan Écophyto vise à réduire l'usage des pesticides de cinquante pour cent."]
    chunks = [{"id": f"d-{i}", "source": f"doc{i}.pdf", "format": "pdf", "page": i + 1, "texte": t}
              for i, t in enumerate(textes)]
    config.DATA.mkdir(parents=True, exist_ok=True)
    np.save(config.VECTORS, embed(textes))
    config.CHUNKS.write_text(json.dumps(chunks, ensure_ascii=False), encoding="utf-8")
    import api
    return TestClient(api.app), api


def test_api_index_et_stats(client):
    c, _ = client
    assert c.post("/index", json={}).json() == {"passages_indexes": 3}
    s = c.get("/stats").json()
    assert s["passages"] == 3 and s["documents"] == 3 and s["par_format"] == {"pdf": 3}


def test_api_reindexer_ne_duplique_pas(client):
    c, _ = client
    c.post("/index", json={})
    assert c.get("/stats").json()["passages"] == 3


def test_api_base_absente(client, monkeypatch, tmp_path):
    c, api = client
    monkeypatch.setitem(api.base, "vecteurs", None)
    monkeypatch.setattr(api, "VECTORS", tmp_path / "absent.npy")
    assert c.post("/search", json={"question": "bio", "k": 2}).status_code == 400
    assert c.get("/stats").json()["passages"] == 0


def test_api_search(client):
    c, _ = client
    p = c.post("/search", json={"question": "réduire l'usage des pesticides", "k": 2}).json()["passages"]
    assert p[0]["source"] == "doc2.pdf" and p[0]["page"] == 3 and 0 < p[0]["score"] <= 1


def test_api_chat(client, monkeypatch):
    c, api = client

    class Faux:
        def raise_for_status(self):
            pass

        def json(self):
            return {"message": {"content": "Dix pour cent [1]."}}

    monkeypatch.setattr(api.httpx, "post", lambda *a, **k: Faux())
    r = c.post("/chat", json={"question": "agriculture biologique surface agricole utile", "k": 2}).json()
    assert r["reponse"] == "Dix pour cent [1]." and r["sources"][0]["source"] == "doc0.pdf"


def test_api_chat_hors_sujet(client, monkeypatch):
    c, api = client
    monkeypatch.setattr(api.httpx, "post", lambda *a, **k: pytest.fail("le LLM ne doit pas être appelé"))
    r = c.post("/chat", json={"question": "zzz qqq xxx", "k": 2}).json()
    assert "ne sais pas" in r["reponse"].lower() and r["sources"] == []


def test_api_chat_ollama_indisponible(client, monkeypatch):
    c, api = client

    def panne(*a, **k):
        raise api.httpx.ConnectError("refusé")

    monkeypatch.setattr(api.httpx, "post", panne)
    assert c.post("/chat", json={"question": "agriculture biologique surface", "k": 2}).status_code == 503
