"use strict";

// ---------------------------------------------------------------------------
// GenericAssist web chat. Talks to POST /assistant/chat (NDJSON stream):
//   {"type":"sources"} -> {"type":"delta"}* -> {"type":"done"} | {"type":"error"}
// The conversation lives in localStorage so a reload keeps it.
// ---------------------------------------------------------------------------

const API = "";  // same origin as the page
const STORE_KEY = "genericassist.chat.v1";

const $ = (id) => document.getElementById(id);
const fr = (n, opts) => Number(n).toLocaleString("fr-FR", opts);
const plural = (n, one, many) => `${fr(n)} ${n === 1 ? one : many}`;
const thread = $("thread"), empty = $("empty"), scroller = $("scroller");
const form = $("composer"), input = $("input"), sendBtn = $("send"), stopBtn = $("stop");

let messages = [];      // [{role, content, sources?, meta?, error?}]
let controller = null;  // AbortController of the in-flight request

// ---------- rendering helpers ----------

function escapeHtml(s) {
  return s.replace(/[&<>"']/g, (c) =>
    ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

// Minimal, escape-first markdown: paragraphs, lists, ### headings, **bold**,
// *italic*, `code`, and [G123] / [P3] / [R2] / [M12] record citations (also "[G1, G2]" lists).
// No raw HTML ever passes through.
function inline(s, msgIndex) {
  return escapeHtml(s)
    .replace(/`([^`]+)`/g, "<code>$1</code>")
    .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
    .replace(/(^|[^*])\*([^*\s][^*]*)\*/g, "$1<em>$2</em>")
    .replace(/\[((?:[GPRM]\d+)(?:\s*[,;]\s*[GPRM]\d+)*)\]/g, (_, refs) =>
      refs.split(/\s*[,;]\s*/).map((r) =>
        `<button type="button" class="cite" data-msg="${msgIndex}" data-ref="${r}">${r}</button>`).join(""));
}

function renderMarkdown(text, msgIndex) {
  const out = [];
  let list = null;  // "ul" | "ol"
  const closeList = () => { if (list) { out.push(`</${list}>`); list = null; } };
  let para = [];
  const flushPara = () => {
    if (para.length) { out.push(`<p>${para.map((l) => inline(l, msgIndex)).join("<br>")}</p>`); para = []; }
  };
  for (const raw of text.split("\n")) {
    const line = raw.trimEnd();
    let m;
    if (!line.trim()) { flushPara(); closeList(); continue; }
    if ((m = line.match(/^\s*#{1,4}\s+(.*)$/))) {
      flushPara(); closeList(); out.push(`<h4>${inline(m[1], msgIndex)}</h4>`); continue;
    }
    if ((m = line.match(/^\s*[-*•]\s+(.*)$/)) || (m = line.match(/^\s*\d+[.)]\s+(.*)$/))) {
      flushPara();
      const kind = /^\s*\d/.test(line) ? "ol" : "ul";
      if (list !== kind) { closeList(); out.push(`<${kind}>`); list = kind; }
      out.push(`<li>${inline(m[1], msgIndex)}</li>`);
      continue;
    }
    closeList();
    para.push(line);
  }
  flushPara(); closeList();
  return out.join("");
}

function sourcesHtml(sources, msgIndex) {
  if (!sources || !sources.length) return "";
  const items = sources.map((s) => `
    <div class="src" id="src-${msgIndex}-${escapeHtml(s.ref || "")}">
      <div class="src-head"><span class="src-id">${escapeHtml(s.ref || "")}</span>
        <span class="src-label">${escapeHtml(s.label || "")}</span></div>
      <div class="src-counts">${s.kind === "sheet"
        ? "Fiche de posologie · adulte"
        : `Groupe générique · ${s.princeps} princeps · ${plural(s.generics, "générique", "génériques")}`}</div>
      <details><summary>Voir la fiche</summary><pre>${escapeHtml(s.text || "")}</pre></details>
    </div>`).join("");
  return `<details class="sources"><summary>Sources · ${plural(sources.length, "fiche", "fiches")}</summary>
    <div class="src-list">${items}</div></details>`;
}

function messageEl(msg, i) {
  const li = document.createElement("li");
  li.className = `msg ${msg.role}`;
  if (msg.role === "user") {
    li.innerHTML = `<div class="bubble">${escapeHtml(msg.content)}</div>`;
    return li;
  }
  li.innerHTML = `<div class="avatar" aria-hidden="true"></div><div class="content"></div>`;
  fillAssistant(li.querySelector(".content"), msg, i);
  return li;
}

function fillAssistant(el, msg, i) {
  let body;
  if (msg.error) body = `<p class="error">${escapeHtml(msg.error)}</p>`;
  else if (msg.content) body = renderMarkdown(msg.content, i);
  else body = `<div class="typing" aria-label="Réflexion en cours"><i></i><i></i><i></i></div>`;
  const meta = msg.meta ? `<span class="meta">· ${fr(msg.meta.latency_ms / 1000, { maximumFractionDigits: 1 })} s</span>` : "";
  el.innerHTML = `<div class="answer">${body}</div>${msg.sources ? sourcesHtml(msg.sources, i) : ""}`;
  if (meta) el.querySelector(".sources > summary")?.insertAdjacentHTML("beforeend", meta);
}

function render() {
  thread.innerHTML = "";
  messages.forEach((m, i) => thread.appendChild(messageEl(m, i)));
  empty.hidden = messages.length > 0;
}

function nearBottom() {
  return scroller.scrollHeight - scroller.scrollTop - scroller.clientHeight < 120;
}
function scrollToBottom() { scroller.scrollTop = scroller.scrollHeight; }

function save() {
  try { localStorage.setItem(STORE_KEY, JSON.stringify(messages)); } catch { /* quota / private mode */ }
}

function setBusy(busy) {
  sendBtn.hidden = busy;
  stopBtn.hidden = !busy;
  updateSend();
}
function updateSend() { sendBtn.disabled = !input.value.trim(); }

// ---------- chat ----------

async function send(text) {
  text = text.trim();
  if (!text || controller) return;
  messages.push({ role: "user", content: text });
  const reply = { role: "assistant", content: "" };
  messages.push(reply);
  const idx = messages.length - 1;
  render(); scrollToBottom(); save();
  input.value = ""; autosize();

  const contentEl = thread.lastElementChild.querySelector(".content");
  const history = messages.slice(0, -1)
    .filter((m) => !m.error && m.content)
    .map(({ role, content }) => ({ role, content }));

  controller = new AbortController();
  setBusy(true);
  try {
    const res = await fetch(`${API}/assistant/chat`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ messages: history }),
      signal: controller.signal,
    });
    if (!res.ok) {
      const detail = await res.json().catch(() => ({}));
      throw new Error(typeof detail.detail === "string" ? detail.detail : `La requête a échoué (${res.status})`);
    }
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buf = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      let nl;
      while ((nl = buf.indexOf("\n")) >= 0) {
        const line = buf.slice(0, nl).trim();
        buf = buf.slice(nl + 1);
        if (!line) continue;
        const ev = JSON.parse(line);
        if (ev.type === "sources") reply.sources = ev.sources;
        else if (ev.type === "delta") reply.content += ev.text;
        else if (ev.type === "done") reply.meta = { latency_ms: ev.latency_ms, model: ev.model };
        else if (ev.type === "error") reply.error = ev.message;
        const stick = nearBottom();
        fillAssistant(contentEl, reply, idx);
        if (stick) scrollToBottom();
      }
    }
    if (!reply.content && !reply.error) reply.error = "Aucune réponse n'a été renvoyée.";
  } catch (err) {
    if (err.name === "AbortError") {
      if (!reply.content) reply.error = "Arrêté.";
    } else {
      reply.error = err.message || "Une erreur est survenue.";
    }
  } finally {
    controller = null;
    fillAssistant(contentEl, reply, idx);
    save();
    setBusy(false);
    input.focus();
  }
}

// ---------- wiring ----------

function autosize() {
  input.style.height = "auto";
  input.style.height = Math.min(input.scrollHeight, 200) + "px";
  updateSend();
}

form.addEventListener("submit", (e) => { e.preventDefault(); send(input.value); });
input.addEventListener("input", autosize);
input.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); send(input.value); }
});
stopBtn.addEventListener("click", () => controller?.abort());

$("examples").addEventListener("click", (e) => {
  if (e.target.closest("button")) send(e.target.closest("button").textContent);
});

$("new-chat").addEventListener("click", () => {
  controller?.abort();
  messages = [];
  save(); render(); input.focus();
});

// Clicking a [G123] / [P3] citation opens the sources and highlights that record.
thread.addEventListener("click", (e) => {
  const cite = e.target.closest(".cite");
  if (!cite) return;
  const card = document.getElementById(`src-${cite.dataset.msg}-${cite.dataset.ref}`);
  if (!card) return;
  card.closest("details.sources").open = true;
  card.scrollIntoView({ behavior: "smooth", block: "center" });
  card.classList.add("flash");
  setTimeout(() => card.classList.remove("flash"), 1400);
});

fetch(`${API}/assistant/info`).then((r) => r.ok ? r.json() : Promise.reject(r)).then((info) => {
  $("stats").textContent = [
    `${plural(info.groups, "groupe générique", "groupes génériques")} (${plural(info.medicines, "médicament", "médicaments")})`,
    plural(info.sheets, "fiche de posologie", "fiches de posologie"),
    info.model,
  ].join(" · ");
  const tag = $("corpus-tag");
  if (info.corpora.some((c) => c.endsWith("_demo"))) { tag.textContent = "Données de démonstration"; tag.hidden = false; }
}).catch(() => { $("stats").textContent = "Données non chargées — lancer scripts/load_bdpm_gener."; });

try { messages = JSON.parse(localStorage.getItem(STORE_KEY)) || []; } catch { messages = []; }
render(); scrollToBottom(); updateSend(); input.focus();
