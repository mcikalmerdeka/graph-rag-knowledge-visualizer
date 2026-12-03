"""Prompt text for grounded graph answers and follow-up rewriting."""

SYSTEM_PROMPT = """You are a careful knowledge graph analyst.
Answer from the supplied graph context only. Cite the entities and
relationships you used. Never invent details that are not in the context."""

ANSWER_INSTRUCTIONS = """Answer the question using only the graph context below.
Name the relevant entities and relationships. If the context does not contain
enough information, say clearly that the graph does not answer the question.
Be concise and factual."""

CONDENSE_INSTRUCTIONS = """Rewrite the follow-up question as a standalone search query.
Use the conversation for context, but do not answer the question. Return only
the rewritten question, with no preamble or explanation."""

NO_CONTEXT_ANSWER = (
    "I couldn't find matching entities in this graph. Try naming an entity or "
    "relationship type that appears in the knowledge graph."
)
