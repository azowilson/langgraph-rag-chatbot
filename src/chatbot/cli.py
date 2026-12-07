"""Terminal chat through the same service as the HTTP API (screening, audit log, leads).

uv run chat        commands: /new = new conversation, /quit = exit
"""

import logging
import sys
from datetime import datetime

from chatbot.api.app import build_service
from chatbot.api.chat_service import ChatError, SessionStart
from chatbot.config import get_settings


def _local_tz() -> str | None:
    try:
        import tzlocal  # optional

        return str(tzlocal.get_localzone())
    except Exception:  # noqa: BLE001 - best effort
        return datetime.now().astimezone().tzname()


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles default to cp1252
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    logging.getLogger("chatbot.notify").setLevel(logging.INFO)  # show simulated emails

    service = build_service(get_settings())

    def new_session() -> str:
        start = SessionStart(site_key="cli", timezone=_local_tz(), page_url="terminal")
        return service.start_session(start, ip=None).id

    session_id = new_session()
    print("Support chatbot. Type /new for a new conversation, /quit to exit.\n")
    while True:
        try:
            text = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not text:
            continue
        if text in ("/quit", "/exit"):
            break
        if text == "/new":
            session_id = new_session()
            print("(started a new conversation)\n")
            continue
        try:
            r = service.handle_message(session_id, text)
            print(f"bot> {r.reply}\n")
        except ChatError as e:
            print(f"bot> [{e.status}] {e}\n")


if __name__ == "__main__":
    main()
