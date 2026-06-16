# Self-Healing RAG Pipeline

Application RAG complète, 100 % locale, basée sur Ollama et le modèle `qwen2.5-coder`. Elle indexe des PDF, récupère les passages pertinents, génère une réponse en français, puis demande à un critic agent de vérifier que la réponse est réellement supportée par les documents. Si la réponse n'est pas fiable, la question est reformulée et le workflow recommence.

## Architecture

```text
Self-Healing-RAG-Pipeline/
├── app/main.py                 # Interface Streamlit
├── backend/                    # Ingestion, retrieval, agents, LangGraph
├── config/settings.yaml        # Paramètres applicatifs
├── data/raw/                   # PDF uploadés
├── data/chroma/                # Index Chroma persistant
├── scripts/reset_index.py      # Réinitialisation de l'index
├── tests/test_pipeline.py      # Tests unitaires
├── requirements.txt
└── run.py
```

## Technologies

Python, Streamlit, LangChain, LangGraph, ChromaDB, sentence-transformers, PyPDF, Ollama, langchain-ollama, Pydantic, YAML et python-dotenv.

Le projet n'utilise pas OpenAI et ne nécessite aucune clé API.

## Installation Windows

Depuis le dossier parent du projet:

```powershell
cd Self-Healing-RAG-Pipeline
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

Installez Ollama depuis le site officiel, puis vérifiez que le modèle obligatoire fonctionne:

```powershell
ollama run qwen2.5-coder
```

Dans un autre terminal, lancez l'application:

```powershell
streamlit run app/main.py
```

Vous pouvez aussi utiliser:

```powershell
python run.py
```

## Utilisation

1. Ouvrez l'interface Streamlit.
2. Uploadez un ou plusieurs PDF.
3. Cliquez sur `Indexer les documents`.
4. Posez une question.
5. Cliquez sur `Générer la réponse`.
6. Consultez la réponse finale, le statut du critic, le nombre de tentatives, les sources et les scores de similarité.

## Workflow LangGraph

```text
START
→ retrieve
→ generate
→ critic
→ si grounded=true : final_answer
→ si grounded=false et retry_count < max_retries : reformulate
→ retrieve
→ generate
→ critic
→ si retry_count >= max_retries : fallback_answer
→ END
```

La réponse de fallback exacte est:

```text
Je n'ai pas assez d'informations dans les documents pour répondre.
```

## Configuration

Les principaux paramètres sont dans `config/settings.yaml`:

- `chunk_size`: taille des chunks, par défaut `800`
- `chunk_overlap`: recouvrement, par défaut `150`
- `top_k`: nombre de chunks récupérés
- `max_retries`: nombre de reformulations autorisées
- `similarity_threshold`: score minimal accepté
- `ollama_model`: `qwen2.5-coder`
- `embedding_model`: `all-MiniLM-L6-v2`
- `max_pdf_size_mb`: limite de taille PDF, par défaut `20`

## Sécurité et robustesse

- Les PDF sont seulement sauvegardés puis lus avec PyPDF.
- Aucun contenu provenant des PDF n'est exécuté.
- Les PDF vides ou illisibles sont signalés.
- Chaque fichier est identifié par SHA256 pour éviter la réindexation.
- Le critic doit produire un JSON validé par Pydantic.
- Si le JSON du critic est invalide, le système bascule vers un résultat non fiable.

## Réinitialiser l'index

```powershell
python scripts/reset_index.py
```

## Tests

```powershell
pytest
```

Les tests couvrent le chunking, le hash SHA256, la validation JSON du critic, le fallback sans document et le chargement YAML.

## Limites

- La qualité dépend du texte réellement extractible depuis les PDF.
- Les PDF scannés sans OCR peuvent ne pas fournir de texte.
- Le premier chargement de `all-MiniLM-L6-v2` peut télécharger le modèle localement.
- Ollama doit être lancé et `qwen2.5-coder` doit être disponible pour générer des réponses.

## Améliorations possibles

- Ajouter OCR pour les PDF scannés.
- Ajouter reranking.
- Afficher une visualisation détaillée des étapes LangGraph.
- Ajouter une évaluation automatique sur un jeu de questions de référence.
