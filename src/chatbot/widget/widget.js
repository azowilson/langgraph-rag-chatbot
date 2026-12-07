/*!
 * Support chat widget - floating chat bubble for any website.
 *
 *   <script src="https://chat.example.com/widget.js" data-site-key="main" async></script>
 *
 * Options (data-* attributes on the script tag):
 *   data-api       API base URL (default: the origin this script was loaded from)
 *   data-site-key  identifies the embedding site (default "default")
 *   data-title     panel title (default "Chat with us")
 *   data-accent    accent colour, e.g. "#0a66c2" (default "#2563eb")
 *   data-position  "right" (default) or "left"
 *
 * Rendered inside a Shadow DOM so the host page's CSS can't affect it (and vice versa).
 * No cookies: the session id is kept in localStorage and sent in the request body.
 * Bot text is rendered with textContent / createElement only (never innerHTML).
 */
(function () {
  "use strict";
  if (window.__supportChatWidgetLoaded) return;
  window.__supportChatWidgetLoaded = true;

  // ------------------------------------------------------------------ config
  var script =
    document.currentScript ||
    (function () {
      var all = document.querySelectorAll('script[src*="widget.js"]');
      return all[all.length - 1];
    })();
  var ds = (script && script.dataset) || {};
  var API = (ds.api || (script ? new URL(script.src, location.href).origin : "")).replace(/\/+$/, "");
  var SITE = (ds.siteKey || "default").slice(0, 100);
  var TITLE = ds.title || "Chat with us";
  var ACCENT = /^#([0-9a-f]{3}|[0-9a-f]{6})$/i.test(ds.accent || "") ? ds.accent : "#2563eb";
  var LEFT = ds.position === "left";
  var STORE_KEY = "supportchat:" + SITE;
  var IDLE_MS = 30 * 60 * 1000; // matches SESSION_IDLE_MINUTES on the server
  var MAX_HISTORY = 60;
  var DEFAULT_MAX_CHARS = 1000;

  // ------------------------------------------------------------------ persisted state
  function load() {
    try {
      return JSON.parse(localStorage.getItem(STORE_KEY) || "null") || {};
    } catch (e) {
      return {};
    }
  }
  var state = Object.assign(
    { sessionId: null, lastActivity: 0, messages: [], notice: "", maxChars: DEFAULT_MAX_CHARS, open: false, blocked: false },
    load()
  );
  function save() {
    try {
      state.messages = state.messages.slice(-MAX_HISTORY);
      localStorage.setItem(STORE_KEY, JSON.stringify(state));
    } catch (e) {
      /* storage full or blocked (private mode): the widget still works for this page */
    }
  }
  function sessionExpired() {
    return !state.sessionId || Date.now() - state.lastActivity > IDLE_MS;
  }

  // ------------------------------------------------------------------ helpers
  function textOn(hex) {
    // Pick black or white text for the accent colour (WCAG relative luminance).
    var h = hex.replace("#", "");
    if (h.length === 3) h = h.split("").map(function (c) { return c + c; }).join("");
    var rgb = [0, 2, 4].map(function (i) {
      var v = parseInt(h.substr(i, 2), 16) / 255;
      return v <= 0.03928 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4);
    });
    var lum = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2];
    return lum > 0.4 ? "#111827" : "#ffffff";
  }

  function localIsoTime() {
    var d = new Date();
    var off = -d.getTimezoneOffset();
    var sign = off >= 0 ? "+" : "-";
    var pad = function (n) { return String(Math.floor(Math.abs(n))).padStart(2, "0"); };
    return (
      d.getFullYear() + "-" + pad(d.getMonth() + 1) + "-" + pad(d.getDate()) +
      "T" + pad(d.getHours()) + ":" + pad(d.getMinutes()) + ":" + pad(d.getSeconds()) +
      sign + pad(off / 60) + ":" + pad(off % 60)
    );
  }

  function el(tag, attrs, children) {
    var node = document.createElement(tag);
    Object.keys(attrs || {}).forEach(function (k) {
      if (k === "text") node.textContent = attrs[k];
      else if (k === "className") node.className = attrs[k];
      else node.setAttribute(k, attrs[k]);
    });
    (children || []).forEach(function (c) { if (c) node.appendChild(c); });
    return node;
  }

  function svg(path, size) {
    var ns = "http://www.w3.org/2000/svg";
    var s = document.createElementNS(ns, "svg");
    s.setAttribute("viewBox", "0 0 24 24");
    s.setAttribute("width", size || 24);
    s.setAttribute("height", size || 24);
    s.setAttribute("aria-hidden", "true");
    s.setAttribute("fill", "none");
    s.setAttribute("stroke", "currentColor");
    s.setAttribute("stroke-width", "2");
    s.setAttribute("stroke-linecap", "round");
    s.setAttribute("stroke-linejoin", "round");
    var p = document.createElementNS(ns, "path");
    p.setAttribute("d", path);
    s.appendChild(p);
    return s;
  }
  var ICON_CHAT = "M21 12a8 8 0 0 1-11.6 7.1L4 20l1-4.6A8 8 0 1 1 21 12z";
  var ICON_CLOSE = "M18 6 6 18M6 6l12 12";
  var ICON_SEND = "M5 12h14M13 6l6 6-6 6";
  var ICON_NEW = "M3 12a9 9 0 1 0 3-6.7L3 8M3 3v5h5";

  // Safe rich text: paragraphs, "- " lists, **bold** and http(s) links. No innerHTML.
  var INLINE = /(\*\*[^*\n]+\*\*|https?:\/\/[^\s<>"')\]]+)/g;
  function appendInline(parent, text) {
    var last = 0;
    text.replace(INLINE, function (match, _g, offset) {
      if (offset > last) parent.appendChild(document.createTextNode(text.slice(last, offset)));
      if (match.indexOf("**") === 0) {
        parent.appendChild(el("strong", { text: match.slice(2, -2) }));
      } else {
        var url = match.replace(/[.,;:!?]+$/, "");
        var a = el("a", { href: url, target: "_blank", rel: "noopener noreferrer nofollow", text: url });
        parent.appendChild(a);
        if (url.length < match.length) parent.appendChild(document.createTextNode(match.slice(url.length)));
      }
      last = offset + match.length;
      return match;
    });
    if (last < text.length) parent.appendChild(document.createTextNode(text.slice(last)));
  }
  function renderRich(container, text) {
    var list = null;
    text.split("\n").forEach(function (line) {
      var item = /^\s*[-*•]\s+(.*)$/.exec(line);
      if (item) {
        if (!list) list = container.appendChild(el("ul"));
        appendInline(list.appendChild(el("li")), item[1]);
        return;
      }
      list = null;
      if (!line.trim()) return;
      var p = el("p", line.trim() === "Sources:" ? { className: "sources" } : {});
      appendInline(p, line);
      container.appendChild(p);
    });
  }

  // ------------------------------------------------------------------ DOM (shadow)
  var host = el("div", { id: "support-chat-widget" });
  host.style.cssText = "position:fixed;z-index:2147483000;bottom:0;" + (LEFT ? "left:0;" : "right:0;") + "width:0;height:0;";
  var root = host.attachShadow({ mode: "open" });
  var onAccent = textOn(ACCENT);
  var side = LEFT ? "left" : "right";

  var style = el("style");
  style.textContent = [
    ":host{all:initial}",
    "*,*::before,*::after{box-sizing:border-box}",
    ".w{--accent:" + ACCENT + ";--on-accent:" + onAccent + ";--bg:#ffffff;--surface:#f3f4f6;--border:#e5e7eb;",
    "--text:#111827;--muted:#6b7280;font:14px/1.45 system-ui,-apple-system,'Segoe UI',Roboto,Helvetica,Arial,sans-serif;color:var(--text)}",
    ".bubble{position:fixed;bottom:20px;" + side + ":20px;width:56px;height:56px;border-radius:50%;border:0;cursor:pointer;",
    "background:var(--accent);color:var(--on-accent);display:grid;place-items:center;",
    "box-shadow:0 6px 20px rgba(0,0,0,.18),0 2px 6px rgba(0,0,0,.12);transition:transform .15s ease}",
    ".bubble:hover{transform:scale(1.05)}",
    ".bubble:focus-visible,.icon:focus-visible,.send:focus-visible,textarea:focus-visible,a:focus-visible{outline:2px solid var(--accent);outline-offset:2px}",
    ".badge{position:absolute;top:2px;right:2px;width:12px;height:12px;border-radius:50%;background:#ef4444;border:2px solid #fff}",
    ".panel{position:fixed;bottom:88px;" + side + ":20px;width:380px;height:min(600px,calc(100vh - 112px));",
    "background:var(--bg);border:1px solid var(--border);border-radius:16px;display:flex;flex-direction:column;overflow:hidden;",
    "box-shadow:0 16px 48px rgba(0,0,0,.18),0 4px 12px rgba(0,0,0,.08);transform-origin:bottom " + side + ";",
    "animation:pop .16s ease-out}",
    "@keyframes pop{from{opacity:0;transform:translateY(8px) scale(.98)}to{opacity:1;transform:none}}",
    ".panel[hidden]{display:none}",
    "header{display:flex;align-items:center;justify-content:space-between;gap:8px;padding:12px 12px 12px 16px;",
    "background:var(--accent);color:var(--on-accent)}",
    ".title{font-weight:600;font-size:15px;display:flex;align-items:center;gap:8px;min-width:0}",
    ".title span{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}",
    ".online{width:8px;height:8px;border-radius:50%;background:#22c55e;flex:none;box-shadow:0 0 0 2px rgba(255,255,255,.6)}",
    ".actions{display:flex;gap:4px}",
    ".icon{width:32px;height:32px;border:0;border-radius:8px;background:transparent;color:inherit;cursor:pointer;display:grid;place-items:center}",
    ".icon:hover{background:rgba(127,127,127,.2)}",
    ".log{flex:1;overflow-y:auto;padding:16px;display:flex;flex-direction:column;gap:10px;background:var(--bg);overscroll-behavior:contain}",
    ".notice{font-size:12px;color:var(--muted);text-align:center;margin:0 8px 4px}",
    ".msg{max-width:85%;padding:9px 12px;border-radius:14px;word-wrap:break-word;overflow-wrap:anywhere}",
    ".msg p{margin:0 0 6px}.msg p:last-child{margin-bottom:0}",
    ".msg ul{margin:4px 0 6px;padding-left:18px}.msg li{margin:2px 0}",
    ".msg a{color:inherit;text-decoration:underline}",
    ".msg .sources{margin-top:8px;font-size:12px;font-weight:600;color:var(--muted)}",
    ".bot{align-self:flex-start;background:var(--surface);border-bottom-left-radius:4px}",
    ".user{align-self:flex-end;background:var(--accent);color:var(--on-accent);border-bottom-right-radius:4px;white-space:pre-wrap}",
    ".sys{align-self:center;max-width:95%;font-size:12px;color:var(--muted);background:transparent;padding:2px 8px;text-align:center}",
    ".typing{display:flex;align-items:center;gap:8px;color:var(--muted);font-size:13px}",
    ".dots{display:inline-flex;gap:3px}.dots i{width:6px;height:6px;border-radius:50%;background:var(--muted);",
    "animation:blink 1.2s infinite ease-in-out}.dots i:nth-child(2){animation-delay:.15s}.dots i:nth-child(3){animation-delay:.3s}",
    "@keyframes blink{0%,80%,100%{opacity:.3}40%{opacity:1}}",
    "form{display:flex;align-items:flex-end;gap:8px;padding:10px 12px;border-top:1px solid var(--border);background:var(--bg)}",
    "textarea{flex:1;resize:none;border:1px solid var(--border);border-radius:12px;padding:9px 12px;font:inherit;color:var(--text);",
    "background:#fff;max-height:120px;min-height:40px;line-height:1.4}",
    "textarea:disabled{background:var(--surface)}",
    ".send{width:40px;height:40px;flex:none;border:0;border-radius:12px;background:var(--accent);color:var(--on-accent);cursor:pointer;display:grid;place-items:center}",
    ".send:disabled{opacity:.4;cursor:default}",
    ".count{font-size:11px;color:var(--muted);text-align:right;padding:0 14px 6px;min-height:0}",
    ".count.over{color:#b91c1c}",
    ".sr{position:absolute;width:1px;height:1px;padding:0;margin:-1px;overflow:hidden;clip:rect(0,0,0,0);border:0}",
    "@media (max-width:480px){.panel{inset:0;width:100%;height:100%;height:100dvh;border-radius:0;border:0}",
    ".w.is-open .bubble{display:none}}",
    "@media (prefers-reduced-motion:reduce){.panel,.bubble,.dots i{animation:none;transition:none}}",
  ].join("");

  var bubble = el("button", { className: "bubble", type: "button", "aria-label": "Open chat", "aria-expanded": "false", "aria-controls": "scw-panel" });
  var iconChat = svg(ICON_CHAT, 26);
  var iconClose = svg(ICON_CLOSE, 24);
  var badge = el("span", { className: "badge", hidden: "" });
  bubble.appendChild(iconChat);
  bubble.appendChild(badge);

  var titleText = el("span", { text: TITLE });
  var btnNew = el("button", { className: "icon", type: "button", "aria-label": "Start a new conversation", title: "New conversation" }, [svg(ICON_NEW, 18)]);
  var btnClose = el("button", { className: "icon", type: "button", "aria-label": "Close chat", title: "Close" }, [svg(ICON_CLOSE, 18)]);
  var log = el("div", { className: "log", role: "log", "aria-live": "polite", "aria-label": "Conversation" });
  var input = el("textarea", { id: "scw-input", rows: "1", placeholder: "Type your question…", "aria-label": "Type your question" });
  var send = el("button", { className: "send", type: "submit", "aria-label": "Send message", disabled: "" }, [svg(ICON_SEND, 18)]);
  var form = el("form", {}, [input, send]);
  var count = el("div", { className: "count", "aria-live": "polite" });
  var panel = el("section", { className: "panel", id: "scw-panel", role: "dialog", "aria-label": TITLE, hidden: "" }, [
    el("header", {}, [
      el("div", { className: "title" }, [el("i", { className: "online", "aria-hidden": "true" }), titleText]),
      el("div", { className: "actions" }, [btnNew, btnClose]),
    ]),
    log,
    form,
    count,
  ]);
  var wrap = el("div", { className: "w" }, [panel, bubble]);
  root.appendChild(style);
  root.appendChild(wrap);

  // ------------------------------------------------------------------ rendering
  function scrollDown() {
    log.scrollTop = log.scrollHeight;
  }

  function renderMessage(m) {
    var node;
    if (m.role === "user") node = el("div", { className: "msg user", text: m.text });
    else if (m.role === "sys") node = el("div", { className: "msg sys", role: "status", text: m.text });
    else {
      node = el("div", { className: "msg bot" });
      renderRich(node, m.text);
    }
    log.appendChild(node);
    return node;
  }

  function renderAll() {
    log.textContent = "";
    if (state.notice) log.appendChild(el("p", { className: "notice", text: state.notice }));
    state.messages.forEach(renderMessage);
    scrollDown();
  }

  function addMessage(role, text, persist) {
    var m = { role: role, text: text };
    renderMessage(m);
    if (persist !== false) {
      state.messages.push(m);
      save();
    }
    scrollDown();
    if (role === "bot" && panel.hidden) badge.hidden = false;
  }

  function showTyping() {
    var label = el("span", { text: "Thinking…" });
    var node = el("div", { className: "msg bot typing", "aria-label": "The assistant is typing" }, [
      el("span", { className: "dots", "aria-hidden": "true" }, [el("i"), el("i"), el("i")]),
      label,
    ]);
    log.appendChild(node);
    scrollDown();
    return {
      setStatus: function (t) { label.textContent = t; },
      remove: function () { node.remove(); },
    };
  }

  var busy = false;
  function updateComposer() {
    var len = input.value.length;
    var max = state.maxChars || DEFAULT_MAX_CHARS;
    send.disabled = busy || state.blocked || !input.value.trim() || len > max;
    input.disabled = state.blocked;
    input.placeholder = state.blocked ? "This chat has been closed" : "Type your question…";
    count.textContent = len > max - 100 ? len + " / " + max : "";
    count.className = "count" + (len > max ? " over" : "");
    input.style.height = "auto";
    input.style.height = Math.min(input.scrollHeight + 2, 120) + "px";
  }

  // ------------------------------------------------------------------ API
  function postJson(path, body) {
    return fetch(API + path, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
  }

  var starting = null;
  function ensureSession() {
    if (!sessionExpired()) return Promise.resolve(state.sessionId);
    if (starting) return starting;
    var tz = null;
    try { tz = Intl.DateTimeFormat().resolvedOptions().timeZone || null; } catch (e) { /* old browser */ }
    starting = postJson("/api/sessions", {
      site_key: SITE,
      timezone: tz,
      locale: navigator.language || null,
      page_url: location.href.slice(0, 2000),
      referrer: (document.referrer || "").slice(0, 2000) || null,
      client_started_at: localIsoTime(),
    })
      .then(function (r) {
        if (!r.ok) throw new Error("session " + r.status);
        return r.json();
      })
      .then(function (data) {
        var hadOld = state.messages.length > 0;
        state.sessionId = data.session_id;
        state.lastActivity = Date.now();
        state.notice = data.notice || "";
        state.maxChars = data.max_message_chars || DEFAULT_MAX_CHARS;
        state.blocked = false;
        state.messages = [];
        if (hadOld) state.messages.push({ role: "sys", text: "New conversation" });
        state.messages.push({ role: "bot", text: data.greeting });
        save();
        renderAll();
        updateComposer();
        return state.sessionId;
      })
      .finally(function () { starting = null; });
    return starting;
  }

  function handleEvent(name, data, typing) {
    if (name === "status") typing.setStatus(data.text);
    else if (name === "reply") {
      addMessage("bot", data.reply);
      if (data.session_status === "blocked") closeChat();
    } else if (name === "error") addMessage("sys", data.detail, false);
  }

  function readStream(response, typing) {
    // Minimal SSE parser over fetch (EventSource can't POST).
    var decoder = new TextDecoder();
    var buffer = "";
    function flush(final) {
      var parts = buffer.split("\n\n");
      buffer = final ? "" : parts.pop();
      parts.forEach(function (block) {
        var name = "message", data = "";
        block.split("\n").forEach(function (line) {
          if (line.indexOf("event:") === 0) name = line.slice(6).trim();
          else if (line.indexOf("data:") === 0) data += line.slice(5).trim();
        });
        if (data) {
          try { handleEvent(name, JSON.parse(data), typing); } catch (e) { /* ignore malformed event */ }
        }
      });
    }
    if (!response.body || !response.body.getReader) {
      return response.text().then(function (t) { buffer = t; flush(true); });
    }
    var reader = response.body.getReader();
    function pump() {
      return reader.read().then(function (r) {
        if (r.done) { flush(true); return; }
        buffer += decoder.decode(r.value, { stream: true });
        flush(false);
        return pump();
      });
    }
    return pump();
  }

  function closeChat() {
    state.blocked = true;
    save();
    updateComposer();
  }

  function sendMessage(text, retried) {
    return ensureSession().then(function (sid) {
      var typing = showTyping();
      return postJson("/api/chat/stream", { session_id: sid, message: text })
        .then(function (r) {
          if (r.ok) return readStream(r, typing);
          return r.json().catch(function () { return {}; }).then(function (data) {
            typing.remove();
            if (r.status === 404 && !retried) {
              state.sessionId = null; // server forgot the session (e.g. redeploy): start over once
              return sendMessage(text, true);
            }
            if (r.status === 403) {
              addMessage("sys", data.detail || "This chat has been closed.", false);
              closeChat();
            } else {
              addMessage("sys", data.detail || "Sorry, something went wrong. Please try again.", false);
            }
          });
        })
        .finally(function () { typing.remove(); });
    });
  }

  function submit() {
    var text = input.value.trim();
    if (!text || busy || state.blocked) return;
    if (text.length > (state.maxChars || DEFAULT_MAX_CHARS)) return;
    busy = true;
    input.value = "";
    addMessage("user", text);
    state.lastActivity = Date.now();
    save();
    updateComposer();
    sendMessage(text)
      .catch(function () {
        addMessage("sys", "Sorry, the chat is unavailable right now. Please try again later.", false);
      })
      .finally(function () {
        busy = false;
        state.lastActivity = Date.now();
        save();
        updateComposer();
        input.focus();
      });
  }

  // ------------------------------------------------------------------ open / close
  function openChat() {
    panel.hidden = false;
    wrap.classList.add("is-open");
    bubble.setAttribute("aria-expanded", "true");
    bubble.setAttribute("aria-label", "Close chat");
    bubble.replaceChild(iconClose, iconChat);
    badge.hidden = true;
    state.open = true;
    save();
    renderAll();
    updateComposer();
    if (sessionExpired() && !state.blocked) {
      ensureSession().catch(function () {
        addMessage("sys", "Sorry, the chat is unavailable right now. Please try again later.", false);
      });
    }
    setTimeout(function () { input.focus(); }, 30);
  }

  function hideChat() {
    panel.hidden = true;
    wrap.classList.remove("is-open");
    bubble.setAttribute("aria-expanded", "false");
    bubble.setAttribute("aria-label", "Open chat");
    if (iconClose.parentNode === bubble) bubble.replaceChild(iconChat, iconClose);
    state.open = false;
    save();
    bubble.focus();
  }

  function endSession() {
    if (state.sessionId && navigator.sendBeacon) {
      try { navigator.sendBeacon(API + "/api/sessions/" + encodeURIComponent(state.sessionId) + "/end"); } catch (e) { /* ignore */ }
    }
  }

  function newConversation() {
    if (busy) return;
    endSession();
    state.sessionId = null;
    state.blocked = false;
    state.messages = [];
    save();
    renderAll();
    ensureSession().catch(function () {
      addMessage("sys", "Sorry, the chat is unavailable right now. Please try again later.", false);
    });
    input.focus();
  }

  // ------------------------------------------------------------------ events
  bubble.addEventListener("click", function () { panel.hidden ? openChat() : hideChat(); });
  btnClose.addEventListener("click", hideChat);
  btnNew.addEventListener("click", newConversation);
  form.addEventListener("submit", function (e) { e.preventDefault(); submit(); });
  input.addEventListener("input", updateComposer);
  input.addEventListener("keydown", function (e) {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
      e.preventDefault();
      submit();
    }
  });
  panel.addEventListener("keydown", function (e) {
    if (e.key === "Escape") {
      e.stopPropagation();
      hideChat();
      return;
    }
    if (e.key !== "Tab") return; // keep keyboard focus inside the open panel
    var items = Array.prototype.filter.call(
      panel.querySelectorAll("button, textarea, a[href]"),
      function (n) { return !n.disabled && n.offsetParent !== null; }
    );
    if (!items.length) return;
    var first = items[0], last = items[items.length - 1];
    var active = root.activeElement;
    if (e.shiftKey && active === first) { e.preventDefault(); last.focus(); }
    else if (!e.shiftKey && active === last) { e.preventDefault(); first.focus(); }
  });
  // Page closed or navigated away: report it so the server can compute chat duration.
  // (Navigation fires this too; the server simply reopens the session on the next message.)
  window.addEventListener("pagehide", function () {
    if (state.sessionId && state.messages.some(function (m) { return m.role === "user"; })) endSession();
  });

  function mount() {
    document.body.appendChild(host);
    if (sessionExpired()) {
      // Stale conversation: keep it out of view until the visitor opens the chat again.
      state.open = false;
    }
    if (state.open) openChat();
  }
  if (document.body) mount();
  else document.addEventListener("DOMContentLoaded", mount);
})();
