"""Emails to the support team: lead / follow-up emails and the daily summary.

`ConsoleNotifier` simulates sending by logging the rendered email. Phase D adds an
`SmtpNotifier` (Cloudflare SMTP on port 587; GCP blocks port 25) with the same interface.
Only data that passed screening is ever passed in here.
"""

import logging
from dataclasses import dataclass, field
from datetime import UTC, datetime
from email.message import EmailMessage
from typing import Protocol
from zoneinfo import ZoneInfo

log = logging.getLogger("chatbot.notify")
SENDER = "chatbot@localhost"


@dataclass
class Visitor:
    company: str | None = None
    company_domain: str | None = None
    isp: str | None = None
    asn: int | None = None
    ip: str | None = None
    city: str | None = None
    region: str | None = None
    country: str | None = None
    timezone: str | None = None
    started_at: datetime | None = None
    duration_s: int = 0
    page_url: str | None = None
    referrer: str | None = None
    company_lookup_enabled: bool = False


@dataclass
class SessionReport:
    session_id: str
    visitor: Visitor
    questions: list[str]
    contact: dict = field(default_factory=dict)
    label: str | None = None
    transcript: list[tuple[str, str]] = field(default_factory=list)  # (role, text)
    withheld: int = 0  # messages hidden from staff (flagged / off-topic / injection)


class Notifier(Protocol):
    def send(self, msg: EmailMessage) -> None: ...


class ConsoleNotifier:
    """Simulates email delivery by logging the message that would be sent."""

    def send(self, msg: EmailMessage) -> None:
        headers = "\n".join(
            f"{k}: {v}" for k, v in msg.items() if not k.startswith(("Content", "MIME"))
        )
        bar = "=" * 72
        log.info(
            "\n%s\n[SIMULATED EMAIL -> %s]\n%s\n\n%s%s",
            bar,
            msg["To"],
            headers,
            msg.get_content(),
            bar,
        )


class CapturingNotifier:
    """Keeps sent emails in memory (tests, dry runs)."""

    def __init__(self) -> None:
        self.sent: list[EmailMessage] = []

    def send(self, msg: EmailMessage) -> None:
        self.sent.append(msg)


# --------------------------------------------------------------------------- rendering


def _duration(seconds: int) -> str:
    m, s = divmod(max(seconds, 0), 60)
    h, m = divmod(m, 60)
    return f"{h}h {m}m {s}s" if h else f"{m}m {s}s"


def _when(v: Visitor) -> str:
    if not v.started_at:
        return "-"
    started = v.started_at if v.started_at.tzinfo else v.started_at.replace(tzinfo=UTC)
    text = started.strftime("%Y-%m-%d %H:%M UTC")
    if v.timezone:
        try:
            local = started.astimezone(ZoneInfo(v.timezone))
            text += f" ({local.strftime('%H:%M')} visitor's local time)"
        except Exception:  # noqa: BLE001 - unknown timezone name: show UTC only
            log.debug("unknown timezone %r", v.timezone)
    return text


def render_visitor(v: Visitor) -> str:
    if v.company:
        company = v.company + (f" ({v.company_domain})" if v.company_domain else "")
    else:
        company = "not identified" + (
            "" if v.company_lookup_enabled else " (company lookup is off)"
        )
    isp = (v.isp or "-") + (f" (AS{v.asn})" if v.asn else "")
    location = ", ".join(x for x in (v.city, v.region, v.country) if x) or "-"
    page = (v.page_url or "-") + (f"  (referrer: {v.referrer})" if v.referrer else "")
    return (
        f"  Company : {company}\n"
        f"  ISP     : {isp}\n"
        f"  Location: {location}\n"
        f"  IP      : {v.ip or '-'}\n"
        f"  Timezone: {v.timezone or '-'}\n"
        f"  Started : {_when(v)}\n"
        f"  Duration: {_duration(v.duration_s)}\n"
        f"  Page    : {page}"
    )


def _transcript(r: SessionReport) -> str:
    lines = [f"  {role:>9}: {text}" for role, text in r.transcript]
    if r.withheld:
        lines.append(
            f"  [{r.withheld} message(s) withheld by moderation/topic screening - see audit log]"
        )
    return "\n".join(lines) or "  (empty)"


def render_lead_email(r: SessionReport, to: str, kind: str = "lead") -> EmailMessage:
    c = r.contact
    msg = EmailMessage()
    msg["To"], msg["From"] = to, SENDER
    if c.get("email"):
        msg["Reply-To"] = c["email"]
    title = "Follow-up question" if kind == "follow_up" else "New contact request"
    msg["Subject"] = f"[Chatbot] {title} from {c.get('name', 'unknown')}"
    questions = "\n".join(f"  - {q}" for q in r.questions) or "  (none)"
    msg.set_content(
        f"""{title} captured by the website chatbot.

Contact
  Name : {c.get("name", "-")}
  Email: {c.get("email", "-")}
  Phone: {c.get("phone", "-")}

Questions the bot could not answer from the knowledge base:
{questions}

Visitor
{render_visitor(r.visitor)}

Conversation id: {r.session_id}

Transcript:
{_transcript(r)}
"""
    )
    return msg


LABEL_TEXT = {"contact_partial": "Partial contact details", "no_contact": "No contact details"}


def render_daily_summary(reports: list[SessionReport], to: str, day: str) -> EmailMessage:
    msg = EmailMessage()
    msg["To"], msg["From"] = to, SENDER
    n_q = sum(len(r.questions) for r in reports)
    msg["Subject"] = (
        f"[Chatbot] Daily summary {day}: {n_q} unanswered question(s), {len(reports)} visitor(s)"
    )
    blocks = []
    for i, r in enumerate(reports, 1):
        contact = ", ".join(f"{k}: {v}" for k, v in r.contact.items() if v) or "none"
        questions = "\n".join(f"    - {q}" for q in r.questions)
        blocks.append(
            f"{i}. {LABEL_TEXT.get(r.label or '', r.label)}  (conversation {r.session_id})\n"
            f"  Contact given: {contact}\n"
            f"  Unanswered questions:\n{questions}\n"
            f"{render_visitor(r.visitor)}"
        )
    body = "\n\n".join(blocks)
    msg.set_content(
        f"""Unanswered questions from website visitors who did not leave complete contact details.
Only questions that passed moderation and the topic check are included.

{body}
"""
    )
    return msg
