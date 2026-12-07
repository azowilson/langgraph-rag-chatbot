# Development plan

Status as of 2026-12-07. **Current phase: C finished. Next: D (email) or E (GCP).** Nothing is committed yet.

| Phase | Scope | Status |
|---|---|---|
| 0 | Core RAG bot: ingest, Qdrant, LangGraph flow, contact capture, CLI | Done |
| A | HTTP API + database (sessions, messages, unanswered questions, leads) and visitor lookup | Done |
| B | Message screening, contact labels, daily summary | Done |
| C | Embeddable chat widget (`/widget.js`) and demo page | Done |
| D | Real email via Cloudflare SMTP with a reliable send queue | **Next (not started)** |
| E | GCP deployment | Planned |
| S | Security hardening of the public API (see below) | Planned, must ship with E |

## Decisions already made

- **Stack:** Python with uv, LangGraph, Qdrant (embedded locally, server in production), FastAPI, SQLAlchemy (SQLite locally, Postgres in production).
- **Models:** Ollama for local work and OpenAI in production (currently `gpt-4.1-mini` and `text-embedding-3-small`). The similarity score threshold is set per embedding provider: 0.5 for Ollama, 0.25 for OpenAI.
- **Knowledge sources:** `/knowledge` with pdf, docx, md and pptx. `.ppt` is ignored for now.
- **Grounding:** the bot answers only from knowledge-base passages, and every answer must cite one. Otherwise it records the question as unanswered and asks for a name plus an email or phone number.
- **Screening:**
  - Over-length and rate-limited messages are rejected and **not stored**.
  - Everything else is stored, flagged messages included, so there's a full audit trail.
  - Only non-flagged company questions go to staff, and a DB trigger enforces this.
- **Visitor data:**
  - IP comes from `TRUSTED_PROXY` (none, gcp or cloudflare).
  - ISP, ASN and city come from DB-IP Lite, which is CC BY 4.0 and needs attribution.
  - Company lookup through ipinfo.io switches on only when `IPINFO_TOKEN` is set.
- **Contact labels:** `contact_captured`, `contact_partial`, `no_contact`.
- **Daily summary:** covers sessions labelled partial or no-contact. It runs on the internal scheduler or from Cloud Scheduler calling `POST /internal/daily-summary`.
- **Widget:**
  - Neutral design with no branding.
  - Allows all origins for now; restrict `ALLOWED_ORIGINS` in `.env` before going live.
  - Replies show progress statuses, then the verified answer, with no word-by-word streaming.
- **Hosting target:** GCP (assumed Cloud Run).

## Phase D: email (next)

- `SmtpNotifier` for Cloudflare SMTP on port 587 with STARTTLS. Credentials come from `.env` locally and Secret Manager in production. `ConsoleNotifier` stays the default.
- An outbox table for lead and summary emails, with retries and backoff. Questions are marked `sent_at` only after a successful send, so a failed send is retried, not lost.
- A setting to pick the notifier (`console` / `smtp`), plus a test-send command.
- Tests use a fake SMTP server and cover failure and retry.

## Phase E: GCP deployment

- Dockerfile and a Cloud Run service.
- Cloud SQL Postgres, with a Postgres LangGraph checkpointer in place of SQLite.
- Alembic migrations, including a check of the Postgres guard trigger.
- Qdrant as a server (VM or Qdrant Cloud) instead of embedded mode.
- Secret Manager holding the OpenAI key, SMTP credentials, `INTERNAL_TOKEN` and `IPINFO_TOKEN`.
- Cloud Scheduler calling the daily-summary endpoint (`SCHEDULER=external`).
- HTTPS load balancer with Cloud Armor. Confirm `TRUSTED_PROXY_HOPS` there with `/internal/whoami`, then switch it off.
- Production `.env` changes: `DEMO_PAGE=false`, `DEBUG_WHOAMI=false`, and a restricted `ALLOWED_ORIGINS`.

## Security hardening (from the 2026-12-07 review)

The site key in the embed snippet is public by design. It is only stored on the session as a label: the server doesn't validate it and it grants nothing. The real secrets stay on the server and never reach the browser: the OpenAI key, `INTERNAL_TOKEN`, `IPINFO_TOKEN` and SMTP credentials. **The risk is the open API.** Anyone can call `/api/sessions` and `/api/chat` directly, which burns OpenAI quota, fills the database with junk and, once Phase D is live, sends fake leads.

### Current gaps

- `ALLOWED_ORIGINS` (CORS) only stops other websites' pages in a browser. Scripts can send any `Origin` header.
- `POST /api/sessions` has no rate limit. The message limits apply per session and per IP and are kept in memory, so creating fresh sessions or spreading requests over many IPs gets around them.
- The session id is a random UUID that acts as a password for that conversation. The widget keeps it and the conversation in the host site's browser storage, so any script on the host page can read them.

### Items, by priority

1. **Spending ceiling:** an OpenAI monthly spend limit plus budget alerts.
2. **Rate limiting at the edge:** Cloud Armor (or Cloudflare) per-IP limits on `/api/*`.
   - Add a per-IP limit on session creation.
   - Move the in-app limiter to Redis/Memorystore once there are several instances.
3. **Bot check on session creation:** an invisible Cloudflare Turnstile or reCAPTCHA Enterprise token, verified on the server before a session is created.
4. **Allowed domains per site key:** a registry mapping each site key to its allowed origins. Reject a session when the `Origin` doesn't match. This deters copying the widget onto other sites; it isn't strong security, since scripts can fake `Origin`.
5. **Lead email cap** per IP and per day, built with Phase D.
6. **Signed session tokens:** short-lived HMAC tokens with an expiry instead of the bare UUID, so sessions also expire on the server.
7. **Production settings:** `ALLOWED_ORIGINS` restricted, `DEMO_PAGE=false`, `DEBUG_WHOAMI=false`, a strong `INTERNAL_TOKEN`, all secrets in Secret Manager. `ConsoleNotifier` output contains visitor contact details, so don't keep those logs.

## Later / open items

- `.ppt` support.
- Llama Guard moderation has only been tested offline.
- Service-network information lives only in an image (a map), so the bot can't answer from it. It needs a text version in `/knowledge`.
- Company names need `IPINFO_TOKEN`.
