# NeuroLex RAG : Agriculture durable en France

## Présentation

Le corpus compte 35 documents en 4 formats : PDF, HTML, Word (.docx) et texte (.txt). Ce sont des rapports officiels (Cour des comptes, Haut Conseil pour le climat, ministère de l'Agriculture, INRAE, FAO, CGAAER), des articles de recherche, de la presse spécialisée et des pages Wikipédia. La liste complète, avec l'URL, la date d'accès et la licence de chaque document, est dans le fichier sources.csv.

On pose une question en langage naturel. Le système retrouve les passages les plus proches dans le corpus, puis un LLM local rédige la réponse uniquement à partir de ces passages. Les sources (fichier, page, extrait) s'affichent sous chaque réponse. Un second mode, "Analyse du corpus", affiche des graphiques sur le corpus.

Tout fonctionne en local, avec des outils libres, sans service cloud payant.

## Architecture

Chaîne de traitement :

data/clean/*.json (fournis dans le dépôt)
-> chunk_embed.py -> data/chunks.json + data/vectors.npy (déjà fournis, à régénérer si besoin)
-> api.py (FastAPI, recherche par similarité cosinus avec numpy)
-> Ollama (Mistral, en local)
-> app.py (interface Streamlit)

Fichiers et outils choisis :

* download.py, check_corpus.py : téléchargement des documents manquants et contrôle du corpus (nombre, formats, licences).

* parse.py : lecture des quatre formats avec pdfplumber (PDF), trafilatura (HTML) et python-docx (Word), puis nettoyage par expressions régulières (mots coupés, espaces multiples, points de sommaire, numéros de page isolés). Les en-têtes et pieds de page répétés sur au moins la moitié des pages sont retirés. Le texte des PDF est gardé page par page pour pouvoir citer la page. Permet de re-générer data/clean/*.json à partir de data/raw si besoin.

* chunk_embed.py, embeddings.py : découpage en passages et vectorisation. Trois stratégies sont codées (taille fixe, paragraphes, titres). La configuration retenue regroupe des paragraphes entiers jusqu'à environ 500 caractères, avec 100 caractères de chevauchement : assez long pour garder le contexte, assez court pour rester précis. Le modèle d'embedding est paraphrase-multilingual-MiniLM-L12-v2 (384 dimensions), choisi parce qu'il est léger, local et multilingue, ce qui compte pour un corpus en français.

* comparer_taille.py : compare 6 configurations de découpage sur les 10 questions de validation.

* api.py : API REST avec FastAPI et Uvicorn. Routes : /health, /index, /stats, /search et /chat.

* app.py, analyse.py : interface Streamlit (conversation avec sources, curseur pour régler K) et graphiques Plotly (formats, mots-clés, taille des passages, passages par document).

* test_pipeline.py, evaluer.py : tests automatiques et évaluation des 10 questions de validation.

* config.py : tous les réglages (découpage, modèle, seuil, URL).

**Choix de la base vectorielle :** les vecteurs et les passages sont stockés dans deux fichiers (vectors.npy et chunks.json), et la recherche est une similarité avec numpy. J'avais envisagé Chroma dans un premier temps, mais il charge des composants (grpc) que la politique de sécurité de Windows bloque sur ma machine. Pour quelques milliers de passages, la recherche exacte est instantanée et sans dépendance fragile. FAISS, Qdrant ou pgvector deviendraient utiles pour des volumes beaucoup plus grands.

**Réglages du RAG :** le LLM est Mistral via Ollama, avec une température de 0 pour des réponses stables. On peut en essayer un autre avec la variable d'environnement LLM. Par défaut, 4 passages sont injectés dans le prompt (le curseur de l'interface règle ce nombre). Le prompt impose de répondre uniquement à partir du contexte, de citer les passages entre crochets et de répondre "Je ne sais pas d'après les documents" si la réponse n'y est pas. Si aucun passage n'atteint le score minimal de 0,3, le LLM n'est même pas appelé.

## Installation

Prérequis : Python 3.10 à 3.12 et Ollama (https://ollama.com). Les commandes sont données pour Windows (PowerShell), dans le dossier du projet. Le dépôt contient déjà les textes nettoyés dans data/clean/, ainsi que data/chunks.json et data/vectors.npy : il n'est donc pas nécessaire de télécharger data/raw ni de relancer le parsing pour démarrer.

1. Créer et activer l'environnement virtuel, puis installer les dépendances :

py -m venv .venv
.venv\Scripts\activate
py -m pip install -r requirements.txt

2. Télécharger le modèle de langage (une seule fois) :

ollama pull mistral

3. Optionnel — récupérer les fichiers bruts dans data/raw (non versionnés) et vérifier le corpus :

py download.py
py check_corpus.py

Si un site bloque le téléchargement, enregistrer le fichier à la main dans data/raw sous le nom indiqué dans sources.csv.

## Utilisation

1. Préparer les données (uniquement si vous modifiez le découpage ou régénérez les données à partir de zéro ; data/clean/*.json, data/chunks.json et data/vectors.npy sont déjà présents dans le dépôt) :

py parse.py
py chunk_embed.py

Le premier script écrit un JSON par document dans data/clean, le second écrit data/chunks.json et data/vectors.npy. Après un changement, il faut redémarrer l'API ou appeler POST /index.

2. Lancer les services, dans trois terminaux ouverts dans le dossier du projet :

* Terminal 1 (Ollama, ou lancer l'application Ollama) :

ollama serve

* Terminal 2 (l'API) :

py -m uvicorn api:app --reload

* Terminal 3 (l'interface) :

py -m streamlit run app.py

3. Ouvrir http://localhost:8501 dans le navigateur. L'API répond sur http://127.0.0.1:8000 : /health donne l'état, /stats le nombre de passages indexés et /docs la documentation interactive. L'index (data/chunks.json et data/vectors.npy) est chargé au premier appel, et un appel à POST /index permet de le recharger.


## Évaluation

Commandes :

py -m pytest -q
py comparer_taille.py
py evaluer.py

Les 20 tests automatiques passent (20 passed). Ils couvrent le nettoyage du texte et le découpage.

**Comparaison des stratégies de découpage (comparer_taille.py) :**

| Stratégie | Taille | Chevauchement | Passages | Long. moy. | Score top-1 | Trouvés | 
| ----- | ----- | ----- | ----- | ----- | ----- | ----- | 
| taille | 300 | 50 | 13 620 | 252 | 0,776 | 6/10 | 
| taille | 500 | 100 | 8 785 | 410 | 0,760 | 8/10 | 
| taille | 1000 | 150 | 4 052 | 817 | 0,737 | 7/10 | 
| **paragraphes** | **500** | **100** | **8 769** | **397** | **0,768** | **8/10** | 
| paragraphes | 1000 | 150 | 4 083 | 784 | 0,737 | 8/10 | 
| titres | 500 | 100 | 3 918 | 799 | 0,755 | 7/10 | 

La configuration retenue (paragraphes, taille 500, chevauchement 100) obtient le meilleur équilibre : elle retrouve 8/10 des sources attendues (ex æquo avec la meilleure couverture) tout en conservant le meilleur score top-1 parmi les configurations à 8/10 (0,768 contre 0,760 à taille fixe et 0,737 à 1000 caractères), sans couper les phrases en plein milieu.

Les 10 questions de validation sont dans questions.md, avec les mots-clés et sources attendus dans questions_attendues.csv. Le script evaluer.py les envoie à l'API, vérifie les mots-clés dans la réponse et la source parmi les passages retrouvés, puis écrit le détail dans evaluation.csv. Il vérifie aussi qu'une question hors corpus reçoit bien la réponse "je ne sais pas". Résultat : 7 questions sur 10.

Le score repose sur des mots-clés : il ne remplace pas une relecture des réponses. Une réponse peut contenir le bon mot-clé sans être juste, et certaines réponses justes peuvent être comptées en échec.

**Limites connues :**

* Les PDF sont découpés page par page : une information à cheval sur deux pages peut être coupée.

* Les tableaux et les listes des PDF sont aplatis en texte, et les PDF en colonnes sont parfois mal reconstitués.

* Certaines pages HTML (JavaScript, abonnement) donnent un texte très court.

* Le modèle local peut se tromper sur les listes longues et sur les chiffres précis, et la qualité des réponses dépend de la machine.

* Le passage qui contient la réponse n'est pas toujours parmi les passages les plus proches de la question.

* La recherche exacte convient à quelques milliers de passages, pas à des millions.

**Sources et licences :**
Les fichiers nettoyés au format JSON (data/clean/*.json), data/chunks.json et data/vectors.npy sont fournis dans le dépôt pour faciliter l'exécution. Les documents bruts d'origine ne sont pas redistribués dans data/raw (retéléchargeables via download.py) et gardent leur licence d'origine, indiquée dans sources.csv.