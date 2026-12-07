"""HTTP API for the chat widget.

    uv run serve        # http://127.0.0.1:8000  (docs at /docs)

Endpoints
    POST /api/sessions              start a chat (captures IP, timezone, page...)
    POST /api/chat                  send a message, get the reply (JSON)
    POST /api/chat/stream           same, as Server-Sent Events: status updates, then the reply
    GET  /widget.js                 the embeddable chat widget
    GET  /demo                      demo host page (only with DEMO_PAGE=true)
    POST /api/sessions/{id}/end     page closed (navigator.sendBeacon)
    GET  /api/health
    POST /internal/daily-summary    Cloud Scheduler target (Bearer INTERNAL_TOKEN)
    GET  /internal/whoami           proxy/IP debugging (only with DEBUG_WHOAMI=true)
"""

import asyncio
import json
import logging
import queue
import sqlite3
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import BackgroundTasks, FastAPI, Header, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import (
    FileResponse,
    HTMLResponse,
    JSONResponse,
    RedirectResponse,
    StreamingResponse,
)
from pydantic import BaseModel, Field

from chatbot.api.chat_service import ChatError, ChatService, SessionStart
from chatbot.api.scheduler import daily_loop
from chatbot.config import Settings, get_settings
from chatbot.graph.builder import SMALL_TALK_REPLIES
from chatbot.visitor.ip import client_ip

log = logging.getLogger(__name__)

WIDGET_DIR = Path(__file__).resolve().parent.parent / "widget"

PRIVACY_NOTICE = (
    "This chat is recorded and may be reviewed by our team to answer your questions "
    "and improve our service."
)


class SessionIn(BaseModel):
    site_key: str | None = Field(None, max_length=100)
    timezone: str | None = Field(None, max_length=64)
    locale: str | None = Field(None, max_length=35)
    page_url: str | None = Field(None, max_length=2000)
    referrer: str | None = Field(None, max_length=2000)
    client_started_at: str | None = Field(None, max_length=40)


class SessionOut(BaseModel):
    session_id: str
    greeting: str
    notice: str
    max_message_chars: int


class ChatIn(BaseModel):
    session_id: str = Field(max_length=36)
    message: str = Field(max_length=20000)  # hard cap; the real limit (413) is in the service


class ChatOut(BaseModel):
    reply: str
    category: str | None
    flagged: bool
    session_status: str


def _sse(event: str, data: dict) -> str:
    payload = json.dumps(data, ensure_ascii=False)
    return f"event: {event}\ndata: {payload}\n\n"


def build_service(settings: Settings) -> ChatService:
    from langgraph.checkpoint.sqlite import SqliteSaver

    from chatbot.contact.notify import ConsoleNotifier
    from chatbot.db.engine import get_sessionmaker
    from chatbot.graph.builder import build_graph
    from chatbot.screening.moderation import get_moderator
    from chatbot.visitor.lookup import IpLookup

    settings.checkpoint_db.parent.mkdir(parents=True, exist_ok=True)
    saver = SqliteSaver(sqlite3.connect(settings.checkpoint_db, check_same_thread=False))
    return ChatService(
        settings=settings,
        db=get_sessionmaker(),
        graph=build_graph(checkpointer=saver),
        moderator=get_moderator(settings),
        notifier=ConsoleNotifier(),
        lookup=IpLookup(settings),
    )


def create_app(service: ChatService | None = None, settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if app.state.service is None:
            app.state.service = build_service(settings)
        svc: ChatService = app.state.service
        if svc.lookup is not None:  # download/open DB-IP databases without blocking startup
            threading.Thread(target=svc.lookup.geo.warm, daemon=True).start()
        task = None
        if settings.scheduler == "internal" and settings.daily_summary_enabled:
            task = asyncio.create_task(
                daily_loop(
                    svc.run_daily_summary,
                    settings.daily_summary_time,
                    settings.daily_summary_timezone,
                )
            )
        yield
        if task:
            task.cancel()

    app = FastAPI(title="Chatbot API", lifespan=lifespan)
    app.state.service = service
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.origins,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "Authorization"],
        allow_credentials=False,  # no cookies: the session id travels in the request body
    )

    def svc() -> ChatService:
        return app.state.service

    def ip_of(request: Request) -> str | None:
        peer = request.client.host if request.client else None
        return client_ip(request.headers, peer, settings.trusted_proxy, settings.trusted_proxy_hops)

    @app.exception_handler(ChatError)
    async def chat_error(_: Request, exc: ChatError):
        return JSONResponse({"detail": str(exc)}, status_code=exc.status)

    @app.get("/", include_in_schema=False)
    def root():
        return RedirectResponse("/docs")

    @app.get("/api/health")
    def health():
        return {"status": "ok"}

    @app.post("/api/sessions", response_model=SessionOut)
    def start_session(body: SessionIn, request: Request, background: BackgroundTasks):
        ip = ip_of(request)
        start = SessionStart(**body.model_dump(), user_agent=request.headers.get("user-agent"))
        s = svc().start_session(start, ip)
        background.add_task(svc().enrich_session, s.id, ip, dict(request.headers))
        return SessionOut(
            session_id=s.id,
            greeting=SMALL_TALK_REPLIES["greeting"],
            notice=PRIVACY_NOTICE,
            max_message_chars=settings.max_message_chars,
        )

    @app.post("/api/chat", response_model=ChatOut)
    def chat(body: ChatIn, request: Request):
        r = svc().handle_message(body.session_id, body.message, ip_of(request))
        return ChatOut(**r.__dict__)

    @app.post("/api/chat/stream")
    def chat_stream(body: ChatIn, request: Request):
        """SSE: `status` events while the bot works, then one `reply` (or `error`) event.

        Rejections (413/429/404/403) happen before streaming starts, as normal JSON errors.
        """
        service = svc()
        service.precheck(body.session_id, body.message, ip_of(request))
        events: queue.Queue = queue.Queue()

        def work() -> None:
            try:
                r = service.process(
                    body.session_id,
                    body.message,
                    on_status=lambda text: events.put(("status", {"text": text})),
                )
                events.put(("reply", r.__dict__))
            except Exception:
                log.exception("chat stream failed for session %s", body.session_id)
                events.put(("error", {"detail": "Sorry, something went wrong. Please try again."}))
            finally:
                events.put(None)

        threading.Thread(target=work, daemon=True).start()

        def stream():
            yield _sse("status", {"text": "Thinking…"})
            while (item := events.get()) is not None:
                yield _sse(*item)

        return StreamingResponse(
            stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get("/widget.js", include_in_schema=False)
    def widget_js():
        return FileResponse(
            WIDGET_DIR / "widget.js",
            media_type="application/javascript; charset=utf-8",
            headers={"Cache-Control": "public, max-age=300"},
        )

    @app.get("/demo", include_in_schema=False)
    def demo_page():
        if not settings.demo_page:
            raise HTTPException(404)
        return HTMLResponse((WIDGET_DIR / "demo.html").read_text(encoding="utf-8"))

    @app.post("/api/sessions/{session_id}/end", status_code=204)
    def end_session(session_id: str):
        svc().end_session(session_id)
        return Response(status_code=204)

    def require_internal(authorization: str | None) -> None:
        token = settings.internal_token.get_secret_value() if settings.internal_token else ""
        if not token:
            raise HTTPException(404)  # internal endpoints are off until a token is configured
        if authorization != f"Bearer {token}":
            raise HTTPException(401)

    @app.post("/internal/daily-summary")
    def daily_summary(authorization: str | None = Header(None)):
        require_internal(authorization)
        return {"questions_sent": svc().run_daily_summary()}

    @app.get("/internal/whoami")
    def whoami(request: Request):
        if not settings.debug_whoami:
            raise HTTPException(404)
        return {
            "peer": request.client.host if request.client else None,
            "resolved_ip": ip_of(request),
            "trusted_proxy": settings.trusted_proxy,
            "trusted_proxy_hops": settings.trusted_proxy_hops,
            "headers": dict(request.headers),
        }

    return app


def main() -> None:
    import argparse

    import uvicorn

    parser = argparse.ArgumentParser(description="Run the chatbot API")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    # proxy_headers=False: the visitor IP is resolved only by TRUSTED_PROXY (visitor/ip.py),
    # not also by uvicorn's own X-Forwarded-For handling.
    uvicorn.run(
        "chatbot.api.app:create_app",
        factory=True,
        host=args.host,
        port=args.port,
        proxy_headers=False,
    )
