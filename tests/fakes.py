"""Shared fakes: deterministic bot services (no Ollama/OpenAI/Qdrant) and moderators."""

import re

from langchain_core.documents import Document

from chatbot.contact.validate import ContactInfo
from chatbot.screening.moderation import ModerationResult
from chatbot.services import Analysis

KB = {"shipping": "We ship to the US and Canada."}


class FakeServices:
    """Rules: 'ignore previous' => injection; 'capital'/'weather' => off-topic;
    a KB keyword => answered; anything else => unanswerable company question."""

    phone_region = "US"

    def analyze(self, messages):
        text = str(messages[-1].content)
        low = text.lower()
        if "ignore previous" in low:
            cat = "prompt_injection"
        elif "capital" in low or "weather" in low:
            cat = "off_topic"
        else:
            cat = "company_question"
        return Analysis(category=cat, standalone_question=text)

    def extract_contact(self, text):
        email = re.search(r"\S+@\S+\.\w+", text)
        phone = re.search(r"\+?\d[\d\s-]{7,}\d", text)
        name = re.search(r"name is (\w+)", text)
        return ContactInfo(
            name=name and name.group(1),
            email=email and email.group(0),
            phone=phone and phone.group(0),
        )

    def retrieve(self, question):
        docs = [
            Document(page_content=v, metadata={"source": "kb.md"})
            for k, v in KB.items()
            if k in question.lower()
        ]
        return docs, (0.8 if docs else 0.1)

    def answer(self, question, docs, messages):
        return f"{docs[0].page_content} [1]" if docs else None


class FakeModerator:
    """Flags messages containing 'NSFW'; raises on 'BOOM' (to test the error path)."""

    def check(self, text):
        if "BOOM" in text:
            return ModerationResult(status="error", model="fake")
        if "NSFW" in text:
            return ModerationResult(
                status="flagged", categories=["sexual"], scores={"sexual": 0.97}, model="fake"
            )
        return ModerationResult(status="ok", model="fake")
