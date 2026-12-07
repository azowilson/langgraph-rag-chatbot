"""The chatbot graph. One invocation == one user turn; state persists per `thread_id`.

    START -> check_contact --(new contact, complete)--> confirm_contact --> END  [lead_ready]
                           --(new contact, partial)---> ask_missing ------> END
                           --(greeting/thanks/bye)----> small_talk -------> END
                           --(anything else)----------> analyze
    analyze --(company_question)--> retrieve -> generate --(answered)----> END
                                                         --(no answer)--> handle_unanswered
            --(off_topic)---------> decline_off_topic -> END        (never sent to staff)
            --(prompt_injection)--> refuse ------------> END        [flagged]

The graph never touches the database or email: it reports `turn_events` and the API
layer (chatbot.api.chat_service) records questions and sends leads. Moderation runs in
the API layer before the graph sees a message.
"""

from typing import cast

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langgraph.graph import END, START, StateGraph
from langgraph.types import Checkpointer

from chatbot.config import get_settings
from chatbot.contact.validate import is_complete, merge_contact, missing_fields
from chatbot.graph.state import State
from chatbot.services import LLMServices, Services, small_talk_kind

ASK_CONTACT = (
    "I'm sorry, I couldn't find information about that in our knowledge base. "
    "If you'd like a member of our staff to follow up with you, please share your name "
    "and an email address or phone number."
)
FORWARDED_AGAIN = (
    "I'm sorry, I couldn't find information about that in our knowledge base. "
    "I've passed this question on to our support team as well, and they'll follow up "
    "using the contact details you gave earlier."
)
SMALL_TALK_REPLIES = {
    "greeting": "Hello! How can I help you today? Ask me anything about our products or services.",
    "thanks": "You're welcome! Is there anything else I can help you with?",
    "bye": "Thanks for chatting with us. Have a great day!",
}


def off_topic_reply(company: str) -> str:
    return (
        f"Sorry, I can only help with questions about {company}. "
        "Is there anything about our products or services I can help you with?"
    )


def refusal_reply(company: str) -> str:
    return f"Sorry, I can only help with questions about {company}."


_TURN_RESET = {
    "category": None,
    "turn_events": [],
    "answer": None,
    "context": [],
    "best_score": None,
    "contact_accepted": False,
    "contact_errors": [],
}


def _last_user_text(state: State) -> str:
    for m in reversed(state["messages"]):
        if isinstance(m, HumanMessage):
            return str(m.content)
    return ""


def build_graph(
    services: Services | None = None, checkpointer: Checkpointer = None, company: str | None = None
):
    svc: Services = services or LLMServices()
    company = company or get_settings().company_name

    # ------------------------------------------------------------------ nodes

    def check_contact(state: State) -> dict:
        update = dict(_TURN_RESET)
        if state.get("contact_status") != "requested":
            return update
        text = _last_user_text(state)
        info = svc.extract_contact(text)
        contact, errors, accepted = merge_contact(
            state.get("contact", {}), info, text, svc.phone_region
        )
        return {
            **update,
            "contact": contact,
            "contact_accepted": accepted,
            "contact_errors": errors,
        }

    def confirm_contact(state: State) -> dict:
        contact = state.get("contact", {})
        how = " and ".join(v for v in (contact.get("email"), contact.get("phone")) if v)
        reply = (
            f"Thank you, {contact.get('name')}! I've passed your details to our support team, "
            f"and a staff member will contact you at {how}. "
            "Is there anything else I can help you with?"
        )
        return {
            "messages": [AIMessage(reply)],
            "contact_status": "sent",
            "category": "contact",
            "turn_events": ["lead_ready"],
        }

    def ask_missing(state: State) -> dict:
        contact = state.get("contact", {})
        parts = []
        if state.get("contact_errors"):
            parts.append("Sorry, " + "; ".join(state.get("contact_errors", [])) + ".")
        if contact.get("name") and state.get("contact_accepted"):
            parts.append(f"Thanks, {contact.get('name')}.")
        parts.append("Could you please also share " + " and ".join(missing_fields(contact)) + "?")
        return {"messages": [AIMessage(" ".join(parts))], "category": "contact"}

    def small_talk(state: State) -> dict:
        kind = small_talk_kind(_last_user_text(state)) or "greeting"
        return {"messages": [AIMessage(SMALL_TALK_REPLIES[kind])], "category": "small_talk"}

    def analyze(state: State) -> dict:
        result = svc.analyze(cast(list[BaseMessage], state.get("messages", [])))
        latest = _last_user_text(state)
        # A first question has nothing to resolve: search with the visitor's exact words.
        # (LLM rewrites tend to add the company name, which every page contains, and that
        # drags retrieval toward generic pages.)
        first = sum(isinstance(m, HumanMessage) for m in state["messages"]) <= 1
        question = latest if first else (result.standalone_question.strip() or latest)
        return {"category": result.category, "question": question}

    def decline_off_topic(state: State) -> dict:
        return {"messages": [AIMessage(off_topic_reply(company))]}

    def refuse(state: State) -> dict:
        return {"messages": [AIMessage(refusal_reply(company))], "turn_events": ["flagged"]}

    def retrieve(state: State) -> dict:
        docs, best = svc.retrieve(state.get("question", ""))
        return {"context": docs, "best_score": best}

    def generate(state: State) -> dict:
        messages = cast(list[BaseMessage], list(state.get("messages", [])))
        answer = svc.answer(state.get("question", ""), state.get("context", []), messages)
        update: dict = {"answer": answer}
        if answer:
            update["messages"] = [AIMessage(answer)]
        return update

    def handle_unanswered(state: State) -> dict:
        if state.get("contact_status") == "sent" and is_complete(state.get("contact", {})):
            return {
                "messages": [AIMessage(FORWARDED_AGAIN)],
                "turn_events": ["unanswered", "follow_up"],
            }
        return {
            "messages": [AIMessage(ASK_CONTACT)],
            "contact_status": "requested",
            "turn_events": ["unanswered"],
        }

    # ----------------------------------------------------------------- routing

    def route_contact(state: State) -> str:
        if state.get("contact_accepted") or state.get("contact_errors"):
            return "confirm_contact" if is_complete(state.get("contact", {})) else "ask_missing"
        return "small_talk" if small_talk_kind(_last_user_text(state)) else "analyze"

    def route_category(state: State) -> str:
        return {
            "off_topic": "decline_off_topic",
            "prompt_injection": "refuse",
        }.get(state.get("category") or "", "retrieve")

    def route_answer(state: State) -> str:
        return END if state.get("answer") else "handle_unanswered"

    g = StateGraph(State)
    for name, fn in [
        ("check_contact", check_contact),
        ("confirm_contact", confirm_contact),
        ("ask_missing", ask_missing),
        ("small_talk", small_talk),
        ("analyze", analyze),
        ("decline_off_topic", decline_off_topic),
        ("refuse", refuse),
        ("retrieve", retrieve),
        ("generate", generate),
        ("handle_unanswered", handle_unanswered),
    ]:
        g.add_node(name, fn)

    g.add_edge(START, "check_contact")
    g.add_conditional_edges(
        "check_contact", route_contact, ["confirm_contact", "ask_missing", "small_talk", "analyze"]
    )
    g.add_conditional_edges("analyze", route_category, ["decline_off_topic", "refuse", "retrieve"])
    g.add_edge("retrieve", "generate")
    g.add_conditional_edges("generate", route_answer, ["handle_unanswered", END])
    for terminal in (
        "confirm_contact",
        "ask_missing",
        "small_talk",
        "decline_off_topic",
        "refuse",
        "handle_unanswered",
    ):
        g.add_edge(terminal, END)

    return g.compile(checkpointer=checkpointer)


def make_graph():
    """Entry point for `langgraph dev` (the server supplies its own checkpointer)."""
    return build_graph()
