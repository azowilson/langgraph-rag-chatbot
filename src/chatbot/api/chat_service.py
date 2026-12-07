"""Orchestrates a chat turn. Independent of FastAPI (the CLI uses it too).

Per message:
  1. length + rate check  -> rejected (413 / 429) and NOT stored
  2. store the raw message (audit log)
  3. clean -> moderate    -> flagged/error: refuse, keep for audit, never sent to staff
  4. LangGraph bot        -> topic check, retrieval, answer, contact capture
  5. record unanswered company questions, update contact label, send lead if ready
"""

import logging
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from langchain_core.messages import HumanMessage
from sqlalchemy import func, select
from sqlalchemy.orm import Session, sessionmaker

from chatbot.config import Settings
from chatbot.contact.notify import (
    Notifier,
    SessionReport,
    Visitor,
    render_daily_summary,
    render_lead_email,
)
from chatbot.contact.validate import is_complete
from chatbot.db.models import ChatSession, Lead, Message, UnansweredQuestion, _aware, utcnow
from chatbot.graph.builder import refusal_reply
from chatbot.screening.clean import clean_text
from chatbot.screening.moderation import Moderator
from chatbot.screening.ratelimit import RateLimiter
from chatbot.visitor.lookup import IpLookup

log = logging.getLogger(__name__)
TRANSCRIPT_MESSAGES = 30

MODERATION_ERROR_REPLY = (
    "Sorry, I couldn't process your message right now. Please try again in a moment."
)
EMPTY_REPLY = "Please type your question and I'll do my best to help."
BLOCKED_REPLY = "This chat has been closed. If you need help, please contact us directly."

# Progress shown in the widget while the bot works (keyed by the node that just finished).
STATUS_AFTER_NODE = {
    "analyze": "Searching our knowledge base…",
    "retrieve": "Writing an answer…",
}


class ChatError(Exception):
    status = 400


class MessageTooLong(ChatError):
    status = 413


class RateLimited(ChatError):
    status = 429


class SessionNotFound(ChatError):
    status = 404


class SessionBlocked(ChatError):
    status = 403


@dataclass
class SessionStart:
    site_key: str | None = None
    timezone: str | None = None
    locale: str | None = None
    page_url: str | None = None
    referrer: str | None = None
    client_started_at: str | None = None
    user_agent: str | None = None


@dataclass
class ChatReply:
    reply: str
    category: str | None
    flagged: bool
    session_status: str


class ChatService:
    def __init__(
        self,
        settings: Settings,
        db: sessionmaker[Session],
        graph,
        moderator: Moderator,
        notifier: Notifier,
        limiter: RateLimiter | None = None,
        lookup: IpLookup | None = None,
    ) -> None:
        self.s = settings
        self.db = db
        self.graph = graph
        self.moderator = moderator
        self.notifier = notifier
        self.limiter = limiter or RateLimiter(
            settings.rate_limit_session_per_minute, settings.rate_limit_ip_per_minute
        )
        self.lookup = lookup
        self.refusal = refusal_reply(settings.company_name)

    # ------------------------------------------------------------------ sessions

    def start_session(self, start: SessionStart, ip: str | None) -> ChatSession:
        with self.db() as db:
            s = ChatSession(
                site_key=start.site_key,
                timezone=start.timezone,
                locale=start.locale,
                page_url=start.page_url,
                referrer=start.referrer,
                client_started_at=start.client_started_at,
                user_agent=start.user_agent,
                ip=ip,
            )
            db.add(s)
            db.commit()
            return s

    def enrich_session(self, session_id: str, ip: str | None, headers: dict | None = None) -> None:
        """IP -> ISP/location/company. Runs in the background; never delays the chat."""
        if self.lookup is None:
            return
        info = self.lookup.lookup(ip, headers)
        with self.db() as db:
            s = db.get(ChatSession, session_id)
            if s is None:
                return
            for f in ("isp", "asn", "company", "company_domain", "country", "region", "city"):
                setattr(s, f, getattr(info, f))
            s.lookup_status = info.status
            db.commit()

    def end_session(self, session_id: str) -> None:
        with self.db() as db:
            s = db.get(ChatSession, session_id)
            if s is None:
                raise SessionNotFound(session_id)
            now = utcnow()
            s.ended_at = now
            s.duration_s = int((now - _aware(s.started_at)).total_seconds())
            db.commit()

    # ------------------------------------------------------------------ messages

    def handle_message(
        self,
        session_id: str,
        text: str,
        ip: str | None = None,
        on_status: Callable[[str], None] | None = None,
    ) -> ChatReply:
        self.precheck(session_id, text, ip)
        return self.process(session_id, text, on_status)

    def precheck(self, session_id: str, text: str, ip: str | None) -> None:
        """1. Checks that reject WITHOUT storing anything (raise ChatError)."""
        if len(text) > self.s.max_message_chars:
            raise MessageTooLong(f"Message too long (max {self.s.max_message_chars} characters).")
        with self.db() as db:
            s = db.get(ChatSession, session_id)
            if s is None:
                raise SessionNotFound(session_id)
            if s.status == "blocked":
                raise SessionBlocked(BLOCKED_REPLY)
        if not self.limiter.allow(session_id, ip):
            log.info("rate limited session=%s ip=%s", session_id, ip)  # ops log: no text
            raise RateLimited("You're sending messages too quickly. Please wait a moment.")

    def process(
        self, session_id: str, text: str, on_status: Callable[[str], None] | None = None
    ) -> ChatReply:
        """Steps 2-5 for a message that passed `precheck`."""
        with self.db() as db:
            s = db.get(ChatSession, session_id)
            # 2. Store first (audit log), exactly as typed.
            msg = Message(session_id=s.id, role="user", text_raw=text)
            db.add(msg)
            s.touch()
            db.commit()

            # 3. Clean + moderate.
            clean = clean_text(text)
            msg.text_clean = clean
            if not clean:
                return self._finish(db, s, msg, EMPTY_REPLY)

            mod = self.moderator.check(clean)
            msg.moderation_status = mod.status
            msg.moderation_categories = mod.categories or None
            msg.moderation_scores = mod.scores or None
            msg.moderation_model = mod.model
            if mod.flagged:
                msg.flagged = True
                msg.blocked_reason = "moderation"
                if mod.status == "error":  # not the visitor's fault: no flag counted
                    return self._finish(db, s, msg, MODERATION_ERROR_REPLY)
                return self._finish(db, s, msg, self._count_flag(s))
            db.commit()  # don't hold a write transaction while the LLM runs

            # 4. The bot.
            state = self._run_graph(s.id, clean, on_status)
            reply = str(state["messages"][-1].content)
            events = state.get("turn_events") or []
            msg.category = state.get("category")

            if "flagged" in events:  # prompt injection: counts toward the flag limit
                msg.blocked_reason = "injection"
                closing = self._count_flag(s)
                if s.status == "blocked":
                    reply = closing
            db.flush()

            # 5. Record, label, notify.
            if "unanswered" in events and not msg.withheld:
                db.add(
                    UnansweredQuestion(
                        session_id=s.id,
                        message_id=msg.id,
                        question=clean,
                        top_score=state.get("best_score"),
                    )
                )
            self._sync_contact(s, state)
            result = self._finish(db, s, msg, reply, commit=False)
            db.flush()
            s.contact_label = self._label(db, s)
            if "lead_ready" in events:
                self._send_lead(db, s, "lead")
            elif "follow_up" in events:
                self._send_lead(db, s, "follow_up")
            db.commit()
            return result

    # ------------------------------------------------------------------ helpers

    def _run_graph(self, thread_id: str, text: str, on_status: Callable[[str], None] | None):
        config = {"configurable": {"thread_id": thread_id}}
        inputs = {"messages": [HumanMessage(text)]}
        if on_status is None:
            return self.graph.invoke(inputs, config=config)
        # Report progress as graph nodes finish; the reply itself is only sent once it has
        # passed the grounding checks (no token streaming of unverified text).
        for update in self.graph.stream(inputs, config=config, stream_mode="updates"):
            for node in update:
                if label := STATUS_AFTER_NODE.get(node):
                    on_status(label)
        return self.graph.get_state(config).values

    def _count_flag(self, s: ChatSession) -> str:
        s.flagged_count += 1
        if s.flagged_count >= self.s.max_flags_per_session:
            s.status = "blocked"
            return BLOCKED_REPLY
        return self.refusal

    def _finish(
        self, db: Session, s: ChatSession, msg: Message, reply: str, commit: bool = True
    ) -> ChatReply:
        """Store the bot reply; it inherits the user message's category/flag so withheld
        exchanges stay withheld as a pair."""
        db.add(
            Message(
                session_id=s.id,
                role="assistant",
                text_raw=reply,
                text_clean=reply,
                category=msg.category,
                flagged=msg.flagged,
                blocked_reason=msg.blocked_reason,
            )
        )
        s.touch()
        if commit:
            db.commit()
        return ChatReply(
            reply=reply, category=msg.category, flagged=msg.flagged, session_status=s.status
        )

    def _sync_contact(self, s: ChatSession, state: dict) -> None:
        c = state.get("contact") or {}
        s.contact_name = c.get("name") or s.contact_name
        s.contact_email = c.get("email") or s.contact_email
        s.contact_phone = c.get("phone") or s.contact_phone
        if state.get("contact_accepted") or state.get("contact_errors"):
            s.contact_attempted = True

    def _contact(self, s: ChatSession) -> dict:
        return {
            k: v
            for k, v in (
                ("name", s.contact_name),
                ("email", s.contact_email),
                ("phone", s.contact_phone),
            )
            if v
        }

    def _label(self, db: Session, s: ChatSession) -> str | None:
        if is_complete(self._contact(s)):
            return "contact_captured"
        n = db.scalar(
            select(func.count())
            .select_from(UnansweredQuestion)
            .where(UnansweredQuestion.session_id == s.id)
        )
        if not n:
            return None
        return "contact_partial" if (s.contact_attempted or self._contact(s)) else "no_contact"

    def _visitor(self, s: ChatSession) -> Visitor:
        return Visitor(
            company=s.company,
            company_domain=s.company_domain,
            isp=s.isp,
            asn=s.asn,
            ip=s.ip,
            city=s.city,
            region=s.region,
            country=s.country,
            timezone=s.timezone,
            started_at=s.started_at,
            duration_s=s.duration_s,
            page_url=s.page_url,
            referrer=s.referrer,
            company_lookup_enabled=bool(
                self.s.ipinfo_token and self.s.ipinfo_token.get_secret_value()
            ),
        )

    def _send_lead(self, db: Session, s: ChatSession, kind: str) -> None:
        all_q = list(
            db.scalars(
                select(UnansweredQuestion)
                .where(UnansweredQuestion.session_id == s.id)
                .order_by(UnansweredQuestion.id)
            )
        )
        # A lead carries every question of the conversation (staff need the full picture,
        # even ones already in a daily summary); a follow-up only the new ones.
        questions = all_q if kind == "lead" else [q for q in all_q if q.sent_at is None]
        msgs = list(
            db.scalars(select(Message).where(Message.session_id == s.id).order_by(Message.id))
        )
        shown = [m for m in msgs if not m.withheld][-TRANSCRIPT_MESSAGES:]
        report = SessionReport(
            session_id=s.id,
            visitor=self._visitor(s),
            questions=[q.question for q in questions],
            contact=self._contact(s),
            transcript=[
                ("user" if m.role == "user" else "assistant", m.text_clean or m.text_raw)
                for m in shown
            ],
            withheld=sum(1 for m in msgs if m.role == "user" and m.withheld),
        )
        email = render_lead_email(report, self.s.support_email, kind)
        lead = Lead(
            session_id=s.id,
            kind=kind,
            name=s.contact_name,
            email=s.contact_email,
            phone=s.contact_phone,
        )
        db.add(lead)
        lead.attempts = 1
        try:
            self.notifier.send(email)
        except Exception as e:  # Phase D adds the retry queue
            lead.status, lead.last_error = "failed", str(e)
            log.exception("lead email failed for session %s", s.id)
            return
        now = utcnow()
        lead.status, lead.sent_at = "sent", now
        for q in questions:
            if q.sent_at is None:
                q.sent_at, q.sent_via = now, kind
        for m in shown:
            m.sent_to_staff = True

    # ------------------------------------------------------------------ daily summary

    def run_daily_summary(self, now: datetime | None = None) -> int:
        """Email unsent unanswered questions from sessions without complete contact details.

        Only sessions idle for `session_idle_minutes` are included (the visitor may still
        leave details). Returns the number of questions sent (0 = no email).
        """
        now = now or datetime.now(UTC)
        cutoff = now - timedelta(minutes=self.s.session_idle_minutes)
        with self.db() as db:
            rows = list(
                db.scalars(
                    select(UnansweredQuestion)
                    .join(ChatSession)
                    .where(
                        UnansweredQuestion.sent_at.is_(None),
                        ChatSession.contact_label.in_(("contact_partial", "no_contact")),
                        ChatSession.last_activity_at < cutoff,
                    )
                    .order_by(UnansweredQuestion.session_id, UnansweredQuestion.id)
                )
            )
            if not rows:
                return 0
            by_session: dict[str, list[UnansweredQuestion]] = {}
            for q in rows:
                by_session.setdefault(q.session_id, []).append(q)
            reports = []
            for sid, qs in by_session.items():
                s = db.get(ChatSession, sid)
                reports.append(
                    SessionReport(
                        session_id=sid,
                        visitor=self._visitor(s),
                        questions=[q.question for q in qs],
                        contact=self._contact(s),
                        label=s.contact_label,
                    )
                )
            day = now.strftime("%Y-%m-%d")
            self.notifier.send(render_daily_summary(reports, self.s.support_email, day))
            msg_ids = [q.message_id for q in rows]
            for q in rows:
                q.sent_at, q.sent_via = now, "daily_summary"
            for m in db.scalars(select(Message).where(Message.id.in_(msg_ids))):
                m.sent_to_staff = True
            db.commit()
            return len(rows)
