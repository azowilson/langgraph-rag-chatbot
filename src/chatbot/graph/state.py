from typing import Literal

from langchain_core.documents import Document
from langgraph.graph import MessagesState

from chatbot.contact.validate import Contact

ContactStatus = Literal["none", "requested", "sent"]

# Per-turn events for the API layer, which owns the database and email:
#   unanswered  - a company question the knowledge base couldn't answer (record it)
#   lead_ready  - contact details just became complete (send the lead email)
#   follow_up   - unanswered question after the lead was already sent (send a follow-up)
#   flagged     - prompt-injection attempt (counts toward the session's flag limit)


class State(MessagesState, total=False):
    # Per-turn working fields (reset at the start of every turn)
    category: str | None  # company_question | off_topic | prompt_injection | small_talk | contact
    question: str  # standalone rewrite of the latest user message
    context: list[Document]
    best_score: float | None
    answer: str | None
    contact_accepted: bool  # this turn's message contained valid new contact details
    contact_errors: list[str]
    turn_events: list[str]

    # Conversation-level fields (persisted by the checkpointer)
    contact: Contact
    contact_status: ContactStatus  # none -> requested (bot couldn't answer) -> sent
