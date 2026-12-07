# LangGraph RAG Chatbot

A customer-support chatbot that answers **only** from documents in `knowledge/`. When it
can't answer, it asks for the user's name plus an email address or phone number, then hands the
lead to the support team (currently simulated by logging the email to the console).

Development phases and status: see [docs/PLAN.md](docs/PLAN.md).

- **Graph:** LangGraph (one invocation per user turn, state persisted per `thread_id`)
- **Vector DB:** Qdrant (embedded on disk by default; set `QDRANT_URL` for a server)
- **Models:** Ollama locally (`llama3.1:8b` + `nomic-embed-text`), OpenAI in production
- **Documents:** `.pdf`, `.docx`, `.md`, `.pptx` (legacy `.ppt` is not supported yet)

## Quick start

```powershell
ollama pull llama3.1:8b
ollama pull nomic-embed-text
copy .env.example .env
uv sync
uv run ingest          # index knowledge/ (incremental; --rebuild to start over)
uv run chat            # terminal chat: /new = new conversation, /quit = exit
uv run pytest          # tests (no Ollama needed)
uv run langgraph dev   # optional: LangGraph Studio
```

Embedded Qdrant locks `data/qdrant`, so don't run `ingest` while `chat` or
`langgraph dev` is running (or point both at a Qdrant server via `QDRANT_URL`).

## How a turn flows

```
START -> check_contact --(new contact, complete)--> notify_support -> END
                       --(new contact, partial)---> ask_missing ----> END
                       --(greeting/thanks/bye)----> small_talk -----> END
                       --(anything else)----------> rewrite -> retrieve -> generate
generate --(answered from knowledge base)--> END
         --(no grounded answer)------------> handle_unanswered -> END
```

Grounding is enforced in two layers:
1. Retrieved chunks below `SCORE_THRESHOLD` (cosine similarity) are discarded. It defaults per
   embedding provider (Ollama 0.5, OpenAI 0.25), because scores differ between models.
2. The LLM must answer from the numbered passages only and cite them, or reply `NO_ANSWER`.

If either layer finds nothing, the bot apologises and asks for contact details. Small talk
is detected with a strict pattern, not by the LLM, so a real question can never skip retrieval.

Contact capture:
- Contact details are extracted only after the bot has asked for them.
- Each value must appear in the user's message, so values the LLM invents are rejected.
- Emails are validated and phone numbers normalised to E.164 (`DEFAULT_PHONE_REGION`).
- Once there's a name plus an email or phone, `notify_support` sends a single lead with the
  unanswered questions and the transcript.
- Unanswered questions after that are forwarded as follow-ups.

## Switching to OpenAI

```powershell
uv sync --extra openai
```
Set `LLM_PROVIDER=openai`, `LLM_MODEL`, `EMBEDDING_PROVIDER=openai`, `EMBEDDING_MODEL` and
`OPENAI_API_KEY` in `.env`, then run `uv run ingest`. Each embedding model gets its own Qdrant
collection, so the vectors never mix. Re-check `SCORE_THRESHOLD` because similarity scores
differ between embedding models.

## Sending real email (Cloudflare SMTP)

`chatbot/contact/notify.py` defines a `Notifier` protocol, and `render_email()` already builds
the full `EmailMessage`. To go live, add an `SmtpNotifier` that sends it with
`smtplib.SMTP(host, 587)` + `starttls()` + `login()` + `send_message()`, then pass it to
`LLMServices(notifier=...)`.

## Layout

```
src/chatbot/
  config.py          settings (.env)
  models.py          chat/embedding factories (ollama | openai)
  vectorstore.py     Qdrant client/collection helpers
  services.py        LLM prompts, retrieval, grounding, small-talk detection
  ingest/            loaders (pdf/docx/md/pptx), chunking, incremental indexer
  contact/           validation + merge, lead email rendering, notifier
  graph/             state + graph builder
  api/               FastAPI app, chat service (screening, audit, leads), scheduler
  db/                SQLAlchemy models + unanswered-question guard trigger
  screening/         cleaning, rate limiting, moderation
  visitor/           visitor IP resolution + DB-IP / ipinfo lookup
  cli.py             terminal chat (same service as the API)
```

## HTTP API (for the chat widget)

```powershell
uv run serve                      # http://127.0.0.1:8000, interactive docs at /docs
```

| Endpoint | Purpose |
|---|---|
| `POST /api/sessions` | Start a chat. Body: `timezone`, `locale`, `page_url`, `referrer`, `client_started_at`, `site_key`. Server adds IP, user agent, then ISP/location/company in the background. |
| `POST /api/chat` | `{session_id, message}` → `{reply, category, flagged, session_status}`. 413 = too long, 429 = rate limited (neither is stored), 403 = session blocked. |
| `POST /api/sessions/{id}/end` | Page closed (`navigator.sendBeacon`). Chatting again reopens the session. |
| `POST /internal/daily-summary` | Cloud Scheduler target. Needs `Authorization: Bearer $INTERNAL_TOKEN`; off (404) without a token. |
| `GET /internal/whoami` | Shows raw proxy headers and the resolved IP. Only with `DEBUG_WHOAMI=true`. |

`uv run chat` uses the same service in-process, so terminal chats are screened, stored and labelled too.

### What happens to each message

1. **Rejected without storing**: longer than `MAX_MESSAGE_CHARS` (413) or over the rate limit (429).
2. **Stored as typed** in `messages`, the audit log. Bot replies are stored too.
3. **Cleaned** (HTML, control characters, whitespace) and **moderated**: OpenAI Moderation, flagged
   when OpenAI flags it *or* any category score reaches `MODERATION_SCORE_THRESHOLD`. Locally,
   `MODERATION_PROVIDER=llama_guard` uses Llama Guard in Ollama (`ollama pull llama-guard3:1b`).
   A moderation failure counts as flagged.
4. **Topic check** (one LLM call that also rewrites follow-ups): `company_question`, `off_topic` or
   `prompt_injection`.
5. **Routing**:
   - flagged / injection: refused, `flagged_count + 1`, blocked after `MAX_FLAGS_PER_SESSION`
   - off-topic: polite decline, no contact request
   - company question: knowledge-base answer, or recorded in `unanswered_questions` plus a contact request

**Only `unanswered_questions` reach staff.** A database trigger rejects any row whose message is flagged
or not a `company_question`. Lead emails show the transcript without flagged or off-topic messages, plus a
"N message(s) withheld" line. The full record stays in the database for auditors.

### Contact labels and the daily summary

| `sessions.contact_label` | Meaning | Staff receive |
|---|---|---|
| `contact_captured` | name plus valid email or phone | lead email immediately (all the session's unanswered questions) |
| `contact_partial` | some details, or invalid ones | daily summary |
| `no_contact` | unanswered question(s), no details | daily summary |
| (null) | nothing unanswered | nothing |

The daily summary includes sessions idle for at least `SESSION_IDLE_MINUTES`, and each question is sent
once (`sent_at`, `sent_via`). It runs in-process at `DAILY_SUMMARY_TIME` / `DAILY_SUMMARY_TIMEZONE`
(`SCHEDULER=internal`). On Cloud Run, set `SCHEDULER=external` and point Cloud Scheduler at
`/internal/daily-summary`. Emails print to the console until SMTP is added (Phase D).

### Visitor details

- **IP**: socket peer, or per `TRUSTED_PROXY`. With `gcp`, `X-Forwarded-For` is counted
  `TRUSTED_PROXY_HOPS` entries from the right (load balancer = 2, plain Cloud Run = 1). With
  `cloudflare`, `CF-Connecting-IP` is used only from Cloudflare IP ranges.
- **ISP / ASN / city / region / country**: [DB-IP Lite](https://db-ip.com) databases, downloaded to
  `data/geoip` on first start (~135 MB) and refreshed monthly. Lookups run locally.
  GCP load balancer headers `X-Client-City` / `X-Client-Region` win when present.
- **Company name**: set `IPINFO_TOKEN` (an ipinfo.io plan that includes company data). The rest of
  the flow is already in place. Only office networks resolve to a company; home and mobile
  visitors show their ISP.
- **Timezone / locale / page / referrer**: sent by the widget. **Start time / duration**: server-side.

IP Geolocation by [DB-IP](https://db-ip.com), licensed under CC BY 4.0. Keep this attribution wherever
location data is shown.

### Database

SQLite (`data/app.db`) locally, with tables created on start. For Postgres (Cloud SQL), run
`uv sync --extra postgres` and set `DATABASE_URL`. The guard trigger is created for both. Conversation
memory lives in `CHECKPOINT_DB`. Alembic migrations and the Postgres checkpointer come with Phase E.

## Chat widget

Add one line to any website, before `</body>`:

```html
<script src="https://YOUR-CHAT-DOMAIN/widget.js" data-site-key="main" async></script>
```

| Attribute | Default | |
|---|---|---|
| `data-site-key` | `default` | Stored on each session, so you can tell sites apart |
| `data-title` | `Chat with us` | Panel title |
| `data-accent` | `#2563eb` | Accent colour (hex). Text on it switches between black and white for contrast |
| `data-position` | `right` | `right` or `left` |
| `data-api` | script origin | API base URL, if the widget and the API are served from different places |

- **Isolated**: renders in a Shadow DOM, so host-page CSS doesn't leak in or out. It sits at the top
  z-index, bottom corner, and goes full screen below 480px.
- **Sessions**: no cookies. The session id and recent messages are kept in `localStorage`, so the chat
  continues across page navigation. A session is created when the visitor first opens the chat, not on
  every page view. After 30 idle minutes the next open starts a new conversation.
- **Replies**: uses `POST /api/chat/stream` (Server-Sent Events). The visitor sees live progress
  ("Searching our knowledge base…", "Writing an answer…"), then the verified reply. Replies are not
  streamed word by word, because each answer is checked for citations before it's shown.
- **Safe rendering**: bot text is built with `textContent`. Only `**bold**`, `- ` lists and http(s)
  links are formatted, and links open in a new tab with `rel="noopener noreferrer nofollow"`.
- **Accessible**: keyboard operable (Enter sends, Shift+Enter adds a new line, Esc closes, focus stays
  in the panel), ARIA labels, a polite live region for new messages, reduced-motion support.
- **Duration**: `navigator.sendBeacon` reports page close to `/api/sessions/{id}/end`.

Try it locally with `DEMO_PAGE=true` and `uv run serve`, then open http://127.0.0.1:8000/demo
(a host page with deliberately hostile CSS). If the host site uses a Content-Security-Policy, allow
the chat domain in `script-src` and `connect-src`.
