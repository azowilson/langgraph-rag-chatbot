"""Database tables: chat sessions, every message (audit log), unanswered questions, leads."""

import uuid
from datetime import UTC, datetime
from typing import ClassVar

from sqlalchemy import (
    JSON,
    DateTime,
    ForeignKey,
    Integer,
    String,
    Text,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def utcnow() -> datetime:
    return datetime.now(UTC)


def new_id() -> str:
    return str(uuid.uuid4())


class Base(DeclarativeBase):
    type_annotation_map: ClassVar[dict] = {datetime: DateTime(timezone=True)}


class ChatSession(Base):
    __tablename__ = "sessions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    site_key: Mapped[str | None] = mapped_column(String(100))
    status: Mapped[str] = mapped_column(String(20), default="active")  # active | blocked

    started_at: Mapped[datetime] = mapped_column(default=utcnow)
    last_activity_at: Mapped[datetime] = mapped_column(default=utcnow)
    # Set when the widget reports the page closed; cleared if the visitor keeps chatting
    # (page navigation also fires the close beacon). Idle timeout covers the rest.
    ended_at: Mapped[datetime | None]
    duration_s: Mapped[int] = mapped_column(Integer, default=0)

    # Visitor (browser-reported)
    timezone: Mapped[str | None] = mapped_column(String(64))
    locale: Mapped[str | None] = mapped_column(String(35))
    client_started_at: Mapped[str | None] = mapped_column(String(40))  # visitor's local time
    page_url: Mapped[str | None] = mapped_column(Text)
    referrer: Mapped[str | None] = mapped_column(Text)
    user_agent: Mapped[str | None] = mapped_column(Text)

    # Visitor (server-side IP lookup)
    ip: Mapped[str | None] = mapped_column(String(45))
    isp: Mapped[str | None] = mapped_column(String(200))
    asn: Mapped[int | None]
    company: Mapped[str | None] = mapped_column(String(200))
    company_domain: Mapped[str | None] = mapped_column(String(200))
    country: Mapped[str | None] = mapped_column(String(100))
    region: Mapped[str | None] = mapped_column(String(100))
    city: Mapped[str | None] = mapped_column(String(100))
    lookup_status: Mapped[str] = mapped_column(String(20), default="pending")

    # Screening & contact
    flagged_count: Mapped[int] = mapped_column(Integer, default=0)
    # contact_captured | contact_partial | no_contact | NULL (no unanswered questions)
    contact_label: Mapped[str | None] = mapped_column(String(20))
    contact_name: Mapped[str | None] = mapped_column(String(200))
    contact_email: Mapped[str | None] = mapped_column(String(320))
    contact_phone: Mapped[str | None] = mapped_column(String(40))
    contact_attempted: Mapped[bool] = mapped_column(default=False)

    messages: Mapped[list["Message"]] = relationship(
        back_populates="session", order_by="Message.id", cascade="all, delete-orphan"
    )
    unanswered: Mapped[list["UnansweredQuestion"]] = relationship(
        back_populates="session", order_by="UnansweredQuestion.id", cascade="all, delete-orphan"
    )

    def touch(self, now: datetime | None = None) -> None:
        now = now or utcnow()
        self.last_activity_at = now
        self.ended_at = None
        self.duration_s = int((now - _aware(self.started_at)).total_seconds())


class Message(Base):
    """Every accepted message (user and assistant), including flagged ones, for auditing."""

    __tablename__ = "messages"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[str] = mapped_column(ForeignKey("sessions.id"), index=True)
    role: Mapped[str] = mapped_column(String(10))  # user | assistant
    text_raw: Mapped[str] = mapped_column(Text)
    text_clean: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(default=utcnow)

    # company_question | off_topic | prompt_injection | small_talk | contact | NULL
    category: Mapped[str | None] = mapped_column(String(30))
    flagged: Mapped[bool] = mapped_column(default=False)
    moderation_status: Mapped[str | None] = mapped_column(String(10))  # ok|flagged|error|skipped
    moderation_categories: Mapped[list | None] = mapped_column(JSON)
    moderation_scores: Mapped[dict | None] = mapped_column(JSON)
    moderation_model: Mapped[str | None] = mapped_column(String(60))
    blocked_reason: Mapped[str | None] = mapped_column(String(20))  # moderation | injection
    sent_to_staff: Mapped[bool] = mapped_column(default=False)

    session: Mapped[ChatSession] = relationship(back_populates="messages")

    @property
    def withheld(self) -> bool:
        """Never shown to staff: flagged, off-topic or injection (user msg and bot reply)."""
        return self.flagged or self.category in ("off_topic", "prompt_injection")


class UnansweredQuestion(Base):
    """Company questions the bot couldn't answer. The only source of questions sent to staff.

    A database trigger (see engine.py) rejects rows whose message isn't an unflagged
    company_question, so flagged content can't reach staff even through a code bug.
    """

    __tablename__ = "unanswered_questions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[str] = mapped_column(ForeignKey("sessions.id"), index=True)
    message_id: Mapped[int] = mapped_column(ForeignKey("messages.id"))
    question: Mapped[str] = mapped_column(Text)
    top_score: Mapped[float | None]
    created_at: Mapped[datetime] = mapped_column(default=utcnow)
    sent_at: Mapped[datetime | None]
    sent_via: Mapped[str | None] = mapped_column(String(20))  # lead | follow_up | daily_summary

    session: Mapped[ChatSession] = relationship(back_populates="unanswered")


class Lead(Base):
    __tablename__ = "leads"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[str] = mapped_column(ForeignKey("sessions.id"), index=True)
    kind: Mapped[str] = mapped_column(String(20))  # lead | follow_up
    name: Mapped[str | None] = mapped_column(String(200))
    email: Mapped[str | None] = mapped_column(String(320))
    phone: Mapped[str | None] = mapped_column(String(40))
    status: Mapped[str] = mapped_column(String(10), default="pending")  # pending | sent | failed
    attempts: Mapped[int] = mapped_column(Integer, default=0)
    last_error: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(default=utcnow)
    sent_at: Mapped[datetime | None]


def _aware(dt: datetime) -> datetime:
    """SQLite returns naive datetimes; treat them as UTC."""
    return dt if dt.tzinfo else dt.replace(tzinfo=UTC)
