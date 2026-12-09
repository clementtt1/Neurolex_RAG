import json
import re
from collections import Counter

import pandas as pd

from config import CHUNKS, CLEAN

STOP = set("""
alors aucun aussi autre avant avec avoir bien cela celui ceux chaque comme comment dans donc dont elle elles
encore entre était être faire fait font leur leurs lors mais même moins nous notamment pour pourrait plus
puis quand que quel quelle quelles quels sans sera sont sous tout tous toute toutes tres très vers vous
cette ces cet ont peut peuvent ainsi selon aux par sur des les une est pas qui ses son
ils nos votre vos mes mon ton tes ta où ni ne se si ou en au du de la le un et
après depuis pendant contre chez afin parmi déjà également ensuite cependant toutefois
""".split())


def charger_documents():
    lignes = []
    for f in sorted(CLEAN.glob("*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        lignes.append({"source": d["source"], "format": d["format"], "nb_caracteres": d["nb_caracteres"]})
    return pd.DataFrame(lignes, columns=["source", "format", "nb_caracteres"])


def charger_passages():
    if not CHUNKS.exists():
        return pd.DataFrame(columns=["id", "source", "format", "page", "taille"])
    df = pd.DataFrame(json.loads(CHUNKS.read_text(encoding="utf-8")))
    df["taille"] = df["texte"].str.len()
    return df.drop(columns=["texte"])


def top_mots(n=15):
    compte = Counter()
    for f in CLEAN.glob("*.json"):
        texte = json.loads(f.read_text(encoding="utf-8"))["texte"].lower()
        compte.update(m for m in re.findall(r"[a-zàâäçéèêëîïôöùûüœ]{4,}", texte) if m not in STOP)
    return pd.DataFrame(compte.most_common(n), columns=["mot", "occurrences"])


def fig_formats(df_docs):
    import plotly.express as px
    c = df_docs["format"].value_counts().reset_index()
    c.columns = ["format", "documents"]
    return px.pie(c, names="format", values="documents", hole=0.4, title="Documents par format")


def fig_mots(df_mots):
    import plotly.express as px
    return px.bar(df_mots.sort_values("occurrences"), x="occurrences", y="mot", orientation="h",
                  title="Mots-clés les plus fréquents")


def fig_tailles(df_passages):
    import plotly.express as px
    return px.histogram(df_passages, x="taille", nbins=30, title="Taille des passages indexés (caractères)")


def fig_passages_par_source(df_passages, n=15):
    import plotly.express as px
    c = df_passages["source"].value_counts().head(n).reset_index()
    c.columns = ["source", "passages"]
    return px.bar(c.sort_values("passages"), x="passages", y="source", orientation="h",
                  title=f"Passages par document (top {n})")
