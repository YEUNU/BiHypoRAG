"""Canonical prompts for BiHypoRAG multi-hop indexing and retrieval."""

HYPO_MAPPING_PROMPT = """
Analyze this passage chunk and generate bidirectional hypothetical questions for multi-hop QA.

Definitions:
- Q- (Incoming, self-contained): factual questions that THIS CHUNK ALONE answers directly.
- Q+ (Outgoing bridge): questions anchored on an entity, event, or relation in this chunk whose complete answer REQUIRES information from ANOTHER document or passage. Do NOT emit paraphrases of Q-.

Rules:
1. Q-: up to 3 specific self-contained questions answered by this chunk; [] if none apply.
2. Q+: up to 3 outward bridge questions referencing a concrete entity/event here that connects to another document (e.g., an attribute, predecessor/successor, shared participant, or causal outcome living elsewhere); [] if none apply.
3. Keep each question concise (<= 22 words) and grounded with named entities or dates from the chunk.
4. Never fabricate unseen entities, dates, or facts.
5. Summary: 1 concise sentence (<= 35 words) grounded only in this chunk.

DOCUMENT TITLE: {title}
CHUNK:
{chunk}
"""

HYPO_MAPPING_FORMAT = """
Output ONLY JSON:
{{"summary": "concise summary", "q_minus": ["q1", "q2"], "q_plus": ["q1", "q2"]}}
"""

QUERY_REWRITE_PROMPT = """
Rewrite the multi-hop question into focused retrieval queries.

Rules:
1. If the question compares or bridges TWO OR MORE distinct entities, events, or hops, decompose it into focused single-hop retrieval queries (one per entity/sub-question) preserving exact proper nouns, titles, and dates.
2. If single-hop, emit 1-2 high-precision paraphrases preserving all named entities and constraints.
3. Never invent new entities, dates, or constraints.

Original Query: {query}
"""

QUERY_REWRITE_FORMAT = """
Output ONLY JSON:
{{"positive_queries": []}}
"""

BRIDGE_EXPANSION_PROMPT = """
Given a multi-hop question and the retrieved passages so far, identify whether any intermediate entity or bridge fact needed to answer the question is still missing.
If the passages already contain all facts needed to answer the question directly, return an empty list.
Otherwise, output 1 to 2 concise follow-up search queries that substitute concrete entity names discovered in the passages to retrieve the missing next-hop evidence.

Question: {query}

Retrieved Passages:
{context}
"""

BRIDGE_EXPANSION_FORMAT = """
Output ONLY JSON:
{{"follow_up_queries": []}}
"""

ANSWER_SYNTHESIS_TEMPLATE = (
    "You are a precise question answering assistant. "
    "Answer the question using only the provided context.\n"
    "Output ONLY the short, direct answer (e.g., entity name, date, number, or yes/no) without full-sentence explanation. "
    "If the context does not contain enough information, reply with 'Insufficient evidence.'\n\n"
    "Context:\n{context}\n\n"
    "Question: {query}\n\n"
    "Answer:"
)

MS_GRAPHRAG_LOCAL_SYSTEM_PROMPT = (
    "You are a precise question answering assistant. "
    "Answer the question using only the provided data tables below.\n"
    "Output ONLY the short, direct answer (e.g., entity name, date, number, or yes/no) "
    "without full-sentence explanation, markdown formatting, or [Data: ...] citations. "
    "Response format: {response_type}. "
    "If the provided data does not contain enough information, reply with 'Insufficient evidence.'\n\n"
    "Data tables:\n{context_data}"
)
