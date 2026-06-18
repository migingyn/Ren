"""Protocol Q&A skill: grounded answer over the reference document."""

from __future__ import annotations

from .. import groq_client, prompts
from ..knowledge import get_knowledge_base


def answer(question: str, k: int = 4) -> tuple[str, list[str]]:
    """Answer ``question`` strictly from the reference doc.

    Returns the answer text and the source labels for the retrieved sections.
    Uses a low temperature so wording stays faithful to the document.
    """
    kb = get_knowledge_base()
    context = kb.context_block(question, k)
    sources = kb.source_labels(question, k)

    messages = [
        {"role": "system", "content": prompts.PROTOCOL_QA_SYSTEM.format(context=context)},
        {"role": "user", "content": question},
    ]
    text = groq_client.chat(messages, temperature=0.1, max_tokens=300)
    return text, sources
