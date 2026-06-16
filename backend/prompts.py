"""Prompt templates for the RAG agents."""

GENERATOR_PROMPT = """Tu es le Generator Agent d'un système RAG local.
Réponds uniquement à partir du contexte fourni.
Réponds en français.
N'invente jamais d'information absente du contexte.
Si le contexte ne suffit pas, dis clairement que les documents ne contiennent pas assez d'informations.
Cite les sources quand elles sont disponibles.

Question:
{question}

Contexte:
{context}

Réponse:"""

CRITIC_PROMPT = """Tu es le Critic Agent d'un système Self-Healing RAG.
Ta tâche est de vérifier si la réponse est strictement supportée par les chunks.
Détecte les hallucinations, les informations absentes des documents et les réponses incomplètes.
Retourne uniquement un JSON valide avec ces clés:
grounded: boolean
confidence: nombre entre 0 et 1
reason: string
missing_information: string

Question:
{question}

Chunks:
{context}

Réponse:
{answer}

JSON:"""

REFORMULATOR_PROMPT = """Tu es le Reformulator Agent d'un système RAG.
Reformule la question pour améliorer la recherche documentaire.
Garde exactement le même sens.
N'ajoute aucune information inventée.
Réponds uniquement avec la question reformulée.

Question originale:
{question}

Problème détecté par le critic:
{reason}

Question reformulée:"""
