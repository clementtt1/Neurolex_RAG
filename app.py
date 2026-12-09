import requests
import streamlit as st

from config import API_URL

st.set_page_config(page_title="NeuroLex RAG", page_icon="🌱", layout="wide")

if "messages" not in st.session_state:
    st.session_state.messages = []

st.sidebar.title("NeuroLex RAG")
st.sidebar.caption("Agriculture durable en France")
mode = st.sidebar.radio("Mode", ["Conversation", "Analyse du corpus"])


def appeler(route, payload=None):
    try:
        if payload is None:
            r = requests.get(f"{API_URL}{route}", timeout=30)
        else:
            r = requests.post(f"{API_URL}{route}", json=payload, timeout=300)
    except requests.exceptions.ConnectionError:
        return None, f"L'API ne répond pas sur {API_URL}. Lancez : uvicorn api:app --reload"
    except requests.exceptions.Timeout:
        return None, "Délai dépassé : réduisez K ou prenez un modèle plus petit."
    if r.status_code >= 400:
        try:
            return None, f"Erreur {r.status_code} : {r.json().get('detail', r.text)}"
        except ValueError:
            return None, f"Erreur {r.status_code} : {r.text}"
    return r.json(), None


def afficher_sources(sources):
    with st.expander(f"Sources ({len(sources)})"):
        for s in sources:
            page = f" · p. {s['page']}" if s.get("page") else ""
            st.markdown(f"**{s['source']}**{page} · proximité {s['score']:.2f}")
            st.caption(s["texte"][:400] + ("…" if len(s["texte"]) > 400 else ""))


if mode == "Conversation":
    k = st.sidebar.slider("K : passages utilisés", 1, 10, 4)
    stats, _ = appeler("/stats")
    if stats:
        st.sidebar.metric("Passages indexés", stats["passages"])
        st.sidebar.caption(f"{stats['documents']} documents · modèle {stats['modele_embedding']}")
    if st.sidebar.button("Effacer la conversation"):
        st.session_state.messages = []
        st.rerun()

    st.title("Posez une question sur le corpus")
    for m in st.session_state.messages:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m.get("sources"):
                afficher_sources(m["sources"])

    question = st.chat_input("Votre question")
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner("Recherche et rédaction en local..."):
                rep, erreur = appeler("/chat", {"question": question, "k": k})
            if erreur:
                st.error(erreur)
                st.session_state.messages.append({"role": "assistant", "content": erreur})
            else:
                st.session_state.messages.append(
                    {"role": "assistant", "content": rep["reponse"], "sources": rep["sources"]})
                st.rerun()
else:
    import analyse
    st.title("Analyse du corpus")
    docs = analyse.charger_documents()
    passages = analyse.charger_passages()
    if docs.empty:
        st.warning("Aucun document dans data/clean : lancez parse.py puis chunk_embed.py.")
    else:
        c1, c2, c3 = st.columns(3)
        c1.metric("Documents", len(docs))
        c2.metric("Caractères (total)", f"{int(docs['nb_caracteres'].sum()):,}".replace(",", " "))
        c3.metric("Passages", len(passages))
        g1, g2 = st.columns(2)
        g1.plotly_chart(analyse.fig_formats(docs), width="stretch")
        n_mots = st.sidebar.slider("Nombre de mots-clés", 5, 30, 15)
        g2.plotly_chart(analyse.fig_mots(analyse.top_mots(n_mots)), width="stretch")
        if not passages.empty:
            g3, g4 = st.columns(2)
            g3.plotly_chart(analyse.fig_tailles(passages), width="stretch")
            g4.plotly_chart(analyse.fig_passages_par_source(passages), width="stretch")
