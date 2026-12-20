"use strict";

// ---------------------------------------------------------------------------
// Consultation view: patient folder -> doctor step -> pharmacist -> final answer.
// Talks to POST /consultation/stream (NDJSON, see core/consultation.py):
//   stage* case guidelines doctor pharmacy* final done | error   (+ ping)
// Uses escapeHtml / inline / renderMarkdown from app.js.
// The last run is kept in localStorage so a reload shows it again.
// ---------------------------------------------------------------------------

const CONSULT_KEY = "genericassist.consult.v1";
const CITE_SCOPE = "c";  // data-msg of citations in this view

const STAGES = [
  ["extract", "Lecture du dossier"],
  ["retrieve", "Recherche dans les recommandations"],
  ["consult", "Analyse du médecin"],
  ["pharmacy", "Vérifications du pharmacien"],
  ["final", "Synthèse finale"],
];

const cv = {
  view: $("consult-view"), result: $("result"), folder: $("folder"),
  run: $("run"), stop: $("run-stop"), clear: $("folder-clear"),
  demo: $("demo-select"), count: $("folder-count"),
};

let run = null;           // see newRun()
let runController = null;
let ticker = null;

function newRun(folder) {
  return {
    folder, startedAt: Date.now(), endedAt: null, active: null,
    stages: {},            // name -> {start, end, ms}
    case: null, guidelines: null, doctor: null,
    pharmacyCount: 0, pharmacy: [],
    final: null, result: null, error: null, stopped: false,
  };
}

// ---------- small helpers ----------

const esc = (v) => escapeHtml(String(v ?? ""));
const secs = (ms) => (ms >= 60000
  ? `${Math.floor(ms / 60000)} min ${String(Math.round((ms % 60000) / 1000)).padStart(2, "0")} s`
  : `${fr(ms / 1000, { maximumFractionDigits: ms < 10000 ? 1 : 0 })} s`);
const cite = (s) => inline(String(s ?? ""), CITE_SCOPE);

// Any JSON value the LLM returned, as readable text.
function plain(v) {
  if (v == null || v === "") return "";
  if (Array.isArray(v)) return v.map(plain).filter(Boolean).join(" · ");
  if (typeof v === "object") {
    return Object.entries(v).map(([k, x]) => `${k}: ${plain(x)}`).join(" · ");
  }
  return String(v);
}

function list(items) {
  const xs = (items || []).map(plain).filter(Boolean);
  return xs.length ? `<ul>${xs.map((x) => `<li>${cite(x)}</li>`).join("")}</ul>` : "";
}

function safeUrl(u) {
  return /^https?:\/\//i.test(u || "") ? u : null;
}

function slug(s) {
  return String(s || "").normalize("NFD").replace(/[̀-ͯ]/g, "")
    .toLowerCase().replace(/[^a-z]+/g, "-");
}

// ---------- rendering ----------

function stageHtml() {
  const now = run.endedAt || Date.now();
  const rows = STAGES.map(([name, label]) => {
    const st = run.stages[name];
    let state = "todo";
    if (st?.failed) state = "failed";
    else if (st?.end != null) state = "done";
    else if (st) state = "active";
    const detail = stageDetail(name);
    const time = st
      ? `<span class="st-time" ${state === "active" ? `data-since="${st.start}"` : ""}>${
        secs((st.end ?? now) - st.start)}</span>`
      : "";
    return `<li class="st ${state}"><span class="st-dot" aria-hidden="true"></span>
      <span class="st-label">${label}</span>${detail ? `<span class="st-detail">${detail}</span>` : ""}${time}</li>`;
  }).join("");
  const total = `<span class="${run.endedAt ? "" : "elapsed"}" data-since="${run.startedAt}">${
    secs(now - run.startedAt)}</span>`;
  return `<div class="card progress"><div class="card-head"><h3>Déroulement</h3>
    <span class="muted">${run.endedAt ? "Durée totale" : "Écoulé"} ${total}</span></div><ol class="stages">${rows}</ol></div>`;
}

function stageDetail(name) {
  if (name === "extract" && run.case) {
    const c = run.case;
    return esc([c.age != null ? `${c.age} ans` : "", c.sex, c.chief_complaint].filter(Boolean).join(" · "));
  }
  if (name === "retrieve" && run.guidelines) {
    const pages = new Set(run.guidelines.sources.map((s) => s.title));
    return `${plural(run.guidelines.sources.length, "extrait", "extraits")} de ${plural(pages.size, "page", "pages")}`;
  }
  if (name === "consult" && run.doctor) {
    const n = run.doctor.medication_requests.length;
    return `${plural(n, "médicament", "médicaments")} à vérifier`;
  }
  if (name === "pharmacy" && run.stages.pharmacy) {
    return `${run.pharmacy.filter(Boolean).length} / ${run.pharmacyCount} traités`;
  }
  return "";
}

function caseHtml(c) {
  const rows = [
    ["Âge", c.age != null ? `${c.age} ans` : ""], ["Sexe", c.sex],
    ["Poids", c.weight_kg != null ? `${fr(c.weight_kg)} kg` : ""],
    ["Grossesse", c.pregnancy], ["Fonction rénale", c.renal], ["Fonction hépatique", c.hepatic],
    ["Allergies", c.allergies], ["Traitement en cours", c.current_meds],
    ["Comorbidités", c.comorbidities], ["Motif de consultation", c.chief_complaint],
    ["Éléments clés", c.key_findings], ["Questions du médecin", c.doctor_questions],
  ].filter(([, v]) => plain(v));
  return `<dl class="kv">${rows.map(([k, v]) => `<dt>${k}</dt><dd>${esc(plain(v))}</dd>`).join("")}</dl>`;
}

function doctorHtml(d) {
  const meds = d.medication_requests.map((m) => `
    <li class="med">
      <div class="med-head"><strong>${esc(m.dci)}</strong>
        <span class="badge line-${slug(m.line)}">${esc(m.line || "—")}</span>
        ${(m.refs || []).length ? cite(`[${m.refs.join(", ")}]`) : ""}</div>
      <div class="muted">${esc(m.indication)}</div>
      ${m.guideline_regimen ? `<div>Schéma des recommandations : ${cite(plain(m.guideline_regimen))}</div>` : ""}
      ${(m.patient_factors || []).length ? `<div class="muted">Facteurs patient : ${esc(plain(m.patient_factors))}</div>` : ""}
      ${m.question_for_pharmacist ? `<div class="ask">Question au pharmacien : ${esc(m.question_for_pharmacist)}</div>` : ""}
    </li>`).join("");
  return `
    <p><strong>${esc(d.diagnosis)}</strong></p>
    ${d.assessment ? `<p>${cite(d.assessment)}</p>` : ""}
    ${(d.management || []).length ? `<h4>Prise en charge</h4>${list(d.management)}` : ""}
    ${(d.red_flags_checked || []).length ? `<h4>Signes d'alerte vérifiés</h4>${list(d.red_flags_checked)}` : ""}
    ${meds ? `<h4>Médicaments soumis au pharmacien</h4><ul class="meds">${meds}</ul>` : ""}
    ${(d.missing_info || []).length ? `<h4>Informations manquantes</h4>${list(d.missing_info)}` : ""}`;
}

function pharmacyHtml() {
  const reqs = run.doctor?.medication_requests || [];
  return `<div class="pharm-grid">${reqs.map((m, i) => {
    const a = run.pharmacy[i];
    if (!a) {
      return `<div class="pharm pending"><div class="med-head"><strong>${esc(m.dci)}</strong>
        <span class="badge">vérification…</span></div></div>`;
    }
    return `<div class="pharm${a.error ? " failed" : ""}">
      <div class="med-head"><strong>${esc(a.dci)}</strong>
        <span class="badge verdict-${slug(a.verdict)}">${esc(a.verdict)}</span>
        <span class="badge cov">${esc({ rcp: "RCP", fiche: "fiche de démonstration", groupe_generique_seul: "groupe générique seul", aucune: "aucune donnée" }[a.coverage] || a.coverage)}</span></div>
      ${a.dosing ? `<div><span class="muted">Posologie :</span> ${cite(plain(a.dosing))}</div>` : ""}
      ${a.regimen_check ? `<div><span class="muted">Comparaison avec les recommandations :</span> ${cite(plain(a.regimen_check))}</div>` : ""}
      ${(a.adjustments || []).length ? `<div class="muted">Adaptations</div>${list(a.adjustments)}` : ""}
      ${(a.cautions || []).length ? `<div class="muted">Précautions</div>${list(a.cautions)}` : ""}
      ${(a.unaddressed_factors || []).length ? `<div class="muted">Non couvert par les sources</div>${list(a.unaddressed_factors)}` : ""}
      ${a.generics ? `<div><span class="muted">Princeps / génériques :</span> ${cite(plain(a.generics))}</div>` : ""}
      ${a.answer ? `<p class="pharm-answer">${cite(a.answer)}</p>` : ""}
    </div>`;
  }).join("")}</div>`;
}

function allSources() {
  if (run.result) return run.result.sources;
  const out = (run.guidelines?.sources || []).map((s) => ({ kind: "guideline", ...s }));
  const seen = new Set(out.map((s) => s.ref));
  for (const a of run.pharmacy) {
    for (const s of a?.sources || []) {
      if (s.ref && !seen.has(s.ref)) { seen.add(s.ref); out.push(s); }
    }
  }
  return out;
}

function sourceCard(s) {
  let head, sub;
  if (s.kind === "guideline") {
    const url = safeUrl(s.url);
    head = esc([s.title, s.section].filter(Boolean).join(" › "));
    sub = `Recommandation RecoMédicales${s.updated ? ` · mise à jour ${esc(s.updated)}` : ""}${
      url ? ` · <a href="${esc(url)}" target="_blank" rel="noopener noreferrer">ouvrir la page ↗</a>` : ""}`;
  } else if (s.kind === "rcp") {
    const url = safeUrl(s.url);
    head = esc(s.label);
    sub = `RCP · ${s.origin === "EMA" ? "information produit de l'EMA (UE)" : "Base de données publique des médicaments (ANSM)"}${s.updated ? ` · mise à jour ${esc(s.updated)}` : ""}${
      url ? ` · <a href="${esc(url)}" target="_blank" rel="noopener noreferrer">ouvrir le RCP ↗</a>` : ""}`;
  } else if (s.kind === "sheet") {
    head = esc(s.label); sub = "Fiche de posologie · adulte (démonstration)";
  } else {
    head = esc(s.label);
    sub = `Groupe générique · ${esc(s.princeps)} princeps · ${plural(s.generics, "générique", "génériques")}`;
  }
  return `<div class="src" id="src-${CITE_SCOPE}-${esc(s.ref)}">
    <div class="src-head"><span class="src-id">${esc(s.ref)}</span><span class="src-label">${head}</span></div>
    <div class="src-counts">${sub}</div>
    <details><summary>Voir le texte</summary><pre>${esc(s.text)}</pre></details></div>`;
}

function section(key, title, body, { open = false, note = "" } = {}) {
  return `<details class="card fold" data-key="${key}" ${open ? "open" : ""}>
    <summary><h3>${title}</h3>${note ? `<span class="muted">${note}</span>` : ""}</summary>
    <div class="fold-body">${body}</div></details>`;
}

function metaHtml() {
  const r = run.result;
  if (!r) return "";
  const u = r.usage || {};
  const tokens = u.prompt_total != null
    ? ` · ${fr(u.prompt_total + u.completion_total)} jetons en ${plural(u.calls, "appel", "appels")}` : "";
  return `<p class="run-meta">${esc(r.model)}${r.reasoning_effort ? ` · effort de raisonnement ${esc(r.reasoning_effort)}` : ""}${tokens}</p>`;
}

function renderConsult() {
  if (!run) {
    cv.result.innerHTML = `
      <div class="consult-empty">
        <h1>Du dossier patient au projet d'ordonnance</h1>
        <p class="lede">Collez un dossier en texte libre ou chargez un patient de démonstration. Trois étapes s'enchaînent :</p>
        <ol class="how">
          <li><strong>Médecin</strong> : lit le dossier et le confronte aux recommandations RecoMédicales <span class="cite static">R</span></li>
          <li><strong>Pharmacien</strong> : vérifie chaque médicament proposé dans son RCP officiel <span class="cite static">M</span> (ANSM ou EMA) et les groupes génériques <span class="cite static">G</span></li>
          <li><strong>Synthèse</strong> : réunit les deux, chaque posologie étant rattachée à une source</li>
        </ol>
        <p class="muted">Compter 3 à 6 minutes par patient.</p>
      </div>`;
    return;
  }
  const open = new Set([...cv.result.querySelectorAll("details[data-key][open]")].map((d) => d.dataset.key));
  const closed = new Set([...cv.result.querySelectorAll("details[data-key]:not([open])")].map((d) => d.dataset.key));
  const isOpen = (k, dflt) => (open.has(k) ? true : closed.has(k) ? false : dflt);

  const parts = [stageHtml()];
  if (run.error) parts.push(`<div class="card error-card"><strong>La consultation a échoué.</strong> ${esc(run.error)}</div>`);
  if (run.stopped) parts.push(`<div class="card error-card">Arrêtée.</div>`);
  if (run.final) {
    parts.push(`<article class="card final"><div class="answer">${renderMarkdown(run.final, CITE_SCOPE)}</div>${metaHtml()}</article>`);
  }
  if (run.case) parts.push(section("case", "Cas patient", caseHtml(run.case), { open: isOpen("case", !run.doctor) }));
  if (run.doctor) {
    parts.push(section("doctor", "Étape médecin", doctorHtml(run.doctor), {
      open: isOpen("doctor", !run.final),
      note: esc(run.doctor.diagnosis.replace(/\s*\[[GPRM]\d+(?:\s*[,;]\s*[GPRM]\d+)*\]/g, "")),
    }));
  }
  if (run.stages.pharmacy && run.doctor?.medication_requests.length) {
    parts.push(section("pharmacy", "Pharmacien", pharmacyHtml(), { open: isOpen("pharmacy", !run.final) }));
  }
  const srcs = allSources();
  if (srcs.length) {
    const qs = run.guidelines?.queries?.length
      ? `<p class="muted">Recherches dans les recommandations : ${run.guidelines.queries.map((q) => `« ${esc(q)} »`).join(", ")}</p>` : "";
    parts.push(section("sources", "Sources", `${qs}<div class="src-list">${srcs.map(sourceCard).join("")}</div>`, {
      open: isOpen("sources", false), note: plural(srcs.length, "source", "sources"),
    }));
  }
  cv.result.innerHTML = parts.join("");
}

// ---------- running ----------

function startStage(name, extra = {}) {
  const now = Date.now();
  if (run.active && run.stages[run.active] && run.stages[run.active].end == null) {
    run.stages[run.active].end = now;
  }
  run.stages[name] = { start: now, end: null };
  run.active = name;
  if (name === "pharmacy") run.pharmacyCount = extra.count || 0;
}

function finishStage(name) {
  if (run.stages[name] && run.stages[name].end == null) run.stages[name].end = Date.now();
}

function handle(ev) {
  switch (ev.type) {
    case "stage": startStage(ev.stage, ev); break;
    case "case": run.case = ev.case; finishStage("extract"); break;
    case "guidelines": run.guidelines = { queries: ev.queries, sources: ev.sources }; finishStage("retrieve"); break;
    case "doctor": run.doctor = ev.doctor; finishStage("consult"); break;
    case "pharmacy": run.pharmacy[ev.index] = ev.answer; break;
    case "final": finishStage("pharmacy"); run.final = ev.text; finishStage("final"); break;
    case "done": run.result = ev.result; run.final = ev.result.final; break;
    case "error": run.error = ev.message; break;
    default: return false;  // ping
  }
  return true;
}

function saveRun() {
  try { localStorage.setItem(CONSULT_KEY, JSON.stringify({ folder: cv.folder.value, run })); } catch { /* quota */ }
}

function setRunning(on) {
  cv.run.hidden = on; cv.stop.hidden = !on;
  cv.folder.readOnly = on; cv.demo.disabled = on; cv.clear.disabled = on;
  clearInterval(ticker);
  ticker = on ? setInterval(tick, 1000) : null;
  updateRun();
}

// Updates the running clocks without re-rendering the cards.
function tick() {
  for (const el of cv.result.querySelectorAll("[data-since]")) {
    if (el.classList.contains("elapsed") || el.closest(".st.active")) {
      el.textContent = secs(Date.now() - Number(el.dataset.since));
    }
  }
}

async function startConsultation() {
  const folder = cv.folder.value.trim();
  if (folder.length < 20 || runController) return;
  run = newRun(folder);
  runController = new AbortController();
  setRunning(true);
  renderConsult();
  try {
    const res = await fetch(`${API}/consultation/stream`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ folder }),
      signal: runController.signal,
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
        if (line && handle(JSON.parse(line))) renderConsult();
      }
    }
    if (!run.result && !run.error) run.error = "La connexion s'est fermée avant la fin de la consultation.";
  } catch (err) {
    if (err.name === "AbortError") run.stopped = true;
    else run.error = err.message || "Une erreur est survenue.";
  } finally {
    runController = null;
    run.endedAt = Date.now();
    const st = run.stages[run.active];
    if (st && st.end == null) { st.end = run.endedAt; st.failed = !run.result; }
    setRunning(false);
    renderConsult();
    saveRun();
  }
}

function updateRun() {
  const n = cv.folder.value.trim().length;
  cv.run.disabled = n < 20 || !!runController;
  cv.count.textContent = n ? plural(n, "caractère", "caractères") : "";
}

// ---------- mode switch ----------

function setMode() {
  const consult = location.hash === "#consultation";
  document.body.classList.toggle("mode-consult", consult);
  $("scroller").hidden = consult;
  document.querySelector(".composer-wrap").hidden = consult;
  $("new-chat").hidden = consult;
  cv.view.hidden = !consult;
  for (const a of document.querySelectorAll(".modes a")) {
    a.setAttribute("aria-current", a.dataset.mode === (consult ? "consultation" : "chat") ? "page" : "false");
  }
  document.title = consult ? "Consultation · GenericAssist" : "GenericAssist";
  (consult ? cv.folder : input).focus();
}

// ---------- wiring ----------

let demos = [];

cv.run.addEventListener("click", startConsultation);
cv.stop.addEventListener("click", () => runController?.abort());
cv.folder.addEventListener("input", () => { updateRun(); cv.demo.value = ""; });
cv.folder.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) { e.preventDefault(); startConsultation(); }
});
cv.clear.addEventListener("click", () => {
  cv.folder.value = ""; cv.demo.value = ""; run = null;
  updateRun(); renderConsult(); saveRun(); cv.folder.focus();
});
cv.demo.addEventListener("change", () => {
  const d = demos.find((x) => x.id === cv.demo.value);
  if (!d) return;
  cv.folder.value = d.text;
  cv.folder.scrollTop = 0;
  updateRun();
});

cv.result.addEventListener("click", (e) => {
  const c = e.target.closest(".cite[data-ref]");
  if (!c) return;
  const card = document.getElementById(`src-${CITE_SCOPE}-${c.dataset.ref}`);
  if (!card) return;
  card.closest("details.fold").open = true;
  card.scrollIntoView({ behavior: "smooth", block: "center" });
  card.classList.add("flash");
  setTimeout(() => card.classList.remove("flash"), 1400);
});

window.addEventListener("hashchange", setMode);

fetch(`${API}/consultation/demo`).then((r) => (r.ok ? r.json() : [])).then((list) => {
  demos = list;
  for (const d of list) {
    const o = document.createElement("option");
    o.value = d.id;
    o.textContent = `${d.id} · ${d.who} — ${d.reason}`;
    cv.demo.appendChild(o);
  }
}).catch(() => {});

try {
  const saved = JSON.parse(localStorage.getItem(CONSULT_KEY));
  if (saved) {
    cv.folder.value = saved.folder || "";
    run = saved.run || null;
    if (run && !run.endedAt) {
      run.endedAt = Date.now();
      run.error ||= "Interrompue par un rechargement de la page.";
      const st = run.stages[run.active];
      if (st && st.end == null) { st.end = run.endedAt; st.failed = true; }
    }
  }
} catch { run = null; }
updateRun();
renderConsult();
setMode();
