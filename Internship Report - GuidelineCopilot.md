|  |  |
| ----- | ----- |
| **Ecole Supérieure en Sciences de l'informatique et du Numérique** | **GuidelineCopilot Project** |
|  |  |

# GuidelineCopilot: A Guideline-Grounded Clinical Decision-Support Prototype for French General Practitioners

### Internship Report

February – December 2026

**Written By**

**[Author Name] – [Class]**

| School’s Supervisor: **[Supervisor Name]** | Project’s Supervisors: **[Supervisor Name(s)]** |
| :---: | :---: |

> **Research prototype — not a medical device.** Every answer must be checked by the
> prescribing doctor. The demo patients are fictional; no real patient data should be
> entered.

---

# ACKNOWLEDGEMENTS

I would like to express my sincere gratitude to my teachers and academic supervisors for
their guidance, their advice and their constant availability throughout this project.
Their support allowed me to progress with confidence, to correct my mistakes and to
deepen my understanding of both software engineering and clinical information systems.

I also thank the project supervisors for their feedback on the technical design and the
evaluation plan. The safety rules in this work follow three simple principles: cite every
claim, never invent a dose, and keep the physician in control.

I am grateful to the teams behind **RecoMédicales**, the **ANSM Base de Données
Publique des Médicaments** and the **European Medicines Agency** for maintaining the
public reference data used by the prototype. I also thank the open-source maintainers of
FastAPI, ChromaDB, rank-bm25, sentence-transformers, Ollama and the other libraries that
made this work possible.

Finally, I thank my family and friends for their encouragement. This work used only
fictional patient data; any remaining error is my own.

---

# Table of Contents

- [Introduction](#introduction)
- [1. Project Context and Objectives](#1-project-context-and-objectives)
  - 1.1 The clinical information problem
  - 1.2 Why retrieval-augmented generation
  - 1.3 Design principles
  - 1.4 Scope and constraints
- [2. System Architecture](#2-system-architecture)
  - 2.1 High-level architecture
  - 2.2 Components
  - 2.3 Request lifecycle and streaming
  - 2.4 Provider abstraction
  - 2.5 Deployment
- [3. Data Foundation](#3-data-foundation)
  - 3.1 The RecoMédicales guideline corpus
  - 3.2 BDPM generic groups and dosing sheets
  - 3.3 The RCP dataset: ANSM and EMA
  - 3.4 Snapshot and reproducibility
  - 3.5 Licensing
- [4. The Three-Step Reasoning Pipeline](#4-the-three-step-reasoning-pipeline)
  - 4.1 Doctor step
  - 4.2 Hybrid retrieval and reranking
  - 4.3 Pharmacist step
  - 4.4 RCP lookup and patient-specific section selection
  - 4.5 Synthesis
  - 4.6 Structured output and failure handling
- [5. Interface, API and Operations](#5-interface-api-and-operations)
  - 5.1 User interface
  - 5.2 API endpoints
  - 5.3 Streaming protocol
  - 5.4 Observability
  - 5.5 CI/CD and tests
- [6. Evaluation and Field Test Reports](#6-evaluation-and-field-test-reports)
  - 6.1 Evaluation protocol
  - 6.2 Demo cohort
  - 6.3 Check definitions
  - 6.4 Overall results
  - 6.5 Field Test 1 – Retrieval of the penicillin-allergy page
  - 6.6 Field Test 2 – RCP interaction filtering
  - 6.7 Field Test 3 – No dose without a source
  - 6.8 Operational findings
  - 6.9 Summary of findings
  - 6.10 Notes on professionalization of testing
- [7. Safety, Limitations and Ethics](#7-safety-limitations-and-ethics)
  - 7.1 Not a medical device
  - 7.2 Data privacy
  - 7.3 Known limitations
  - 7.4 Licensing
  - 7.5 Failure modes and mitigations
- [8. Future Work](#8-future-work)
- [9. Conclusion](#9-conclusion)
- [Glossary](#glossary)
- [References](#references)

---

# Introduction

French general practitioners work under constant time pressure. For a single consultation,
they must combine two very different kinds of medical knowledge: narrative clinical
guidelines, which describe the diagnosis, the work-up and the general management of a
condition, and the official product information of each medicine, which states the dose,
the contraindications, the interactions, the pregnancy warnings and the monitoring
requirements. The first is spread across a large guideline encyclopedia; the second is
spread across thousands of regulatory documents. Finding the right page, reading it, and
checking every proposed medicine against the patient's age, kidney function, pregnancy
status, allergies and current treatments is slow, repetitive and easy to get wrong.

General-purpose language models can write a plausible answer, but they cannot be trusted
to recall the exact dose of a medicine, the latest contraindication, or the interaction
between two drugs. They also rarely show where their claims come from. In a clinical
setting, an answer without a source is difficult to verify and therefore difficult to
use.

**GuidelineCopilot** is a research prototype that addresses this problem with a
source-first, role-separated retrieval-augmented generation (RAG) pipeline. The user
pastes a free-text patient folder. The application:

1. extracts the clinically relevant facts and a small set of French search queries;
2. retrieves the relevant sections of the **RecoMédicales** guideline encyclopedia;
3. proposes a diagnosis, a management plan and one medication request per drug;
4. sends every medication request to a **pharmacist** step that reads the official
   **RCP** (Résumé des Caractéristiques du Produit) sections from the ANSM or the EMA,
   checks the patient's factors and current medicines, and returns a coverage, a verdict
   and a dose only when a source supports it;
5. merges the two steps into a cited French answer with sections for the synthesis, the
   management, the proposed treatment, the drugs to avoid and the points of vigilance.

The interface is in French and streams each step as it completes. The codebase is a
Python 3.11 application built with FastAPI, ChromaDB, BM25, a cross-encoder reranker and a
static web front end. It ships with a prebuilt data snapshot, so a fresh clone can run
without a long ingestion step.

This report documents the design, the data foundation, the reasoning pipeline, the
evaluation and the field tests of the prototype. It also states clearly what the
prototype does **not** do: it is not a medical device, it has not been clinically
validated, and it must not be used with real patient data in its current form.

## Report at a glance

| Item | Value |
|---|---|
| Project | GuidelineCopilot — clinical decision support for French general practitioners |
| Type | Research prototype, not a medical device |
| Main stack | Python 3.11, FastAPI, ChromaDB, rank-bm25, sentence-transformers, static HTML/CSS/JS |
| Chat models | DeepSeek V4.1 Flash through OpenCode, or a local Ollama model |
| Embedding model | Ollama `bge-m3` |
| Guideline corpus | 3,709 chunks from the RecoMédicales encyclopedia |
| Drug corpora | 1,700 BDPM generic groups, 10 demo dosing sheets |
| RCP dataset | 3,854 entries (2,283 ANSM + 1,571 EMA), 26,910 sections |
| Evaluation | 10 fictional patients; last recorded run 10/10 on every scored check |
| Test suite | 124 tests, all passing in about 4 seconds |
| Status | Research prototype; physician validation required |

---

# 1. Project Context and Objectives

## 1.1 The clinical information problem

A French primary-care consultation combines two reference systems.

**RecoMédicales** is a practical clinical encyclopedia for general practitioners. Each
page covers a condition, a score or a clinical tool: epidemiology, red flags, diagnosis,
first-line treatment, follow-up and sources. It is written in French, updated regularly,
and organised around the questions a GP actually asks. It answers the question *what
should I do for this patient?*

The **RCP** is the official product information of a medicine, legally approved by the
ANSM in France or by the EMA for European authorisations. Its sections 4.1 to 4.7 cover
indications, posology, contraindications, warnings, interactions, pregnancy and
breastfeeding, and driving. The RCP answers the question *how can I prescribe this
medicine safely for this patient?*

The **BDPM** (Base de Données Publique des Médicaments) is the ANSM's public catalogue of
medicines. It provides the list of marketed medicines, their compositions, their generic
groups and the reference brand (the *princeps*) of each group.

In practice, the GP has to navigate all three. The information is fragmented, the
documents are long, and the relevant passage often depends on a patient-specific factor:
a penicillin allergy, a creatinine clearance of 38 mL/min, a pregnancy at 28 weeks, or a
current treatment with clopidogrel. Missing one of these factors can turn a correct
guideline recommendation into an unsafe prescription.

## 1.2 Why retrieval-augmented generation

A large language model trained on general text does not have reliable, up-to-date access
to the French RCPs or to the current RecoMédicales pages. It may remember a dose
approximately, mix two brands, or apply an adult dose to a renal patient. Retrieval-
augmented generation reduces this risk by separating the problem into two parts:

- a **retriever** finds the passages that are relevant to the question;
- a **generator** writes the answer using those passages, and cites them.

This architecture has three benefits for clinical use. First, the answer can be traced
back to a source. Second, the source can be updated without retraining the model. Third,
the model can be instructed to say "the data does not cover this" instead of filling the
gap from memory.

RAG alone is not sufficient. Retrieval can miss the right page, long documents can
dilute the relevant passage, and the model can still invent a dose that is not in the
records. The project therefore adds two further ideas: a **role separation** between the
doctor, the pharmacist and the synthesis, and **deterministic guards** for the most
dangerous outputs.

## 1.3 Design principles

| Principle | How it is implemented |
|---|---|
| Source-first | Every clinical claim carries a citation: `[R<n>]` for a guideline excerpt, `[M<n>]` for an RCP section, `[P<n>]` for a dosing sheet, `[G<n>]` for a BDPM generic group. The interface opens the source. |
| No invented dose | The pharmacist may return a dose only when its coverage is `rcp` or `fiche`. The rule is enforced in code, not only in the prompt. |
| Separation of roles | The doctor proposes; the pharmacist verifies the medicines; the synthesis reconciles the two and may not add a drug or a dose that neither step produced. |
| Physician in control | The answer ends with "Aide à la décision — à valider par le médecin prescripteur." A pharmacy suggestion is never turned into a prescription. |
| Reproducibility | The extraction runs at temperature 0.0 and the other steps at 0.1; the data snapshot is versioned by a manifest; the evaluation is scripted. |
| Privacy by design | The demo patients are fictional; the provider is configurable, including a local Ollama deployment. |
| French first | Prompts, clinical vocabulary and the user interface are in French. The medicines assistant answers in the language of the user's latest message. |

## 1.4 Scope and constraints

**In scope**

- Adult primary-care cases written as free text.
- French clinical guidelines and French RCPs, with EMA product information as a fallback.
- A three-step pipeline: doctor, pharmacist, synthesis.
- A second tab for questions about medicines: usual dosing, princeps and generics.
- A streaming web interface and a JSON API.
- A reproducible evaluation on ten fictional patients.

**Out of scope**

- Real patient data, clinical validation or regulatory approval.
- Electronic health record integration, e-prescription, reimbursement or prices.
- Paediatric, obstetric or specialist prescribing beyond the demo cases.
- A complete pharmacological interaction engine.
- A guarantee of correctness. The prototype is a decision aid, not a decision maker.

---

# 2. System Architecture

## 2.1 High-level architecture

```text
┌──────────────────────────────────────────────────────────────┐
│  Browser — French static UI (apps/web)                       │
│  Consultation tab  |  Medicines tab                          │
└───────────────────────────┬──────────────────────────────────┘
                            │ HTTP + NDJSON streams
┌───────────────────────────▼──────────────────────────────────┐
│  FastAPI application (apps/api)                              │
│  /consultation  /consultation/stream  /assistant/chat        │
│  request ID · LLM session · JSON logs · token usage          │
└───────────────┬──────────────────────────┬───────────────────┘
                │                          │
┌───────────────▼──────────────┐  ┌────────▼───────────────────┐
│  Doctor step (core/doctor)   │  │  Pharmacist step           │
│  extract → retrieve →        │  │  (core/pharmacy)           │
│  consult                     │  │  RCP lookup + BDPM search  │
└───────────────┬──────────────┘  └────────┬───────────────────┘
                │                          │
┌───────────────▼──────────────────────────▼───────────────────┐
│  Hybrid retrieval (core/retrieval)                           │
│  BM25 keyword search  +  Chroma dense vectors                │
│  Reciprocal Rank Fusion  +  cross-encoder reranker           │
└───────────────┬──────────────────────────┬───────────────────┘
                │                          │
┌───────────────▼──────────────┐  ┌────────▼───────────────────┐
│  Snapshot index              │  │  RCP dataset               │
│  snapshot/chroma_bge-m3.tgz  │  │  snapshot/rcp_fr.json.gz   │
│  3,709 + 1,700 + 10 chunks   │  │  3,854 entries             │
└───────────────┬──────────────┘  └────────────────────────────┘
                │
┌───────────────▼──────────────────────────────────────────────┐
│  Chat provider — OpenAI-compatible API                       │
│  OpenCode (DeepSeek V4.1 Flash) | Ollama | OpenAI            │
└──────────────────────────────────────────────────────────────┘
```

*Figure 1 — High-level architecture of GuidelineCopilot.*

The design keeps the clinical logic in `core/`, the HTTP layer in `apps/api/`, and the
presentation in `apps/web/`. This separation makes it possible to run the pipeline from a
script or an evaluation harness without going through the web interface.

## 2.2 Components

| Path | Responsibility |
|---|---|
| `apps/api/` | FastAPI application, configuration, routers for consultation, assistant and health. |
| `apps/web/` | Static French user interface: HTML, CSS and JavaScript, with no build step. |
| `core/doctor/` | Patient-case extraction, guideline retrieval, doctor consultation. |
| `core/pharmacy/` | Pharmacist step, RCP lookup, per-patient section selection. |
| `core/bdpm/` | BDPM catalogue, RCP page parser, EMA PDF parser, generic groups. |
| `core/assistant/` | Medicines chat and dosing-sheet parsing. |
| `core/retrieval/` | BM25 store, Chroma vector store, hybrid retrieval, cross-encoder reranker. |
| `core/llm.py` | Provider-agnostic chat client, LLM session, token usage. |
| `core/snapshot.py` | First-run unpacking of the shipped index. |
| `core/consultation.py` | Full doctor → pharmacy → synthesis workflow. |
| `scripts/` | Source download, index loaders, RCP builders, snapshot builder, runners, evaluations. |
| `scrape/` | Construction of the RecoMédicales encyclopedia Markdown. |
| `demo/` | Fictional patients, demo RCPs, demo BDPM subset and dosing sheets. |
| `tests/` | Unit and integration tests (124 tests). |
| `snapshot/` | Prebuilt Chroma index, RCP dataset and manifest. |

## 2.3 Request lifecycle and streaming

A consultation starts with `POST /consultation/stream` and a free-text folder of 20 to
20,000 characters. The HTTP middleware assigns a request ID and opens one LLM session for
the whole case. The workflow then runs in a worker thread and pushes events into a queue.
The router serialises those events as NDJSON, one JSON object per line.

The user sees the case extraction, the search queries, the guideline excerpts, the
doctor's proposal, each pharmacist answer and the final synthesis as they become
available. A heartbeat event (`{"type": "ping"}`) is emitted every 15 seconds so that a
long LLM call does not look like a dead connection. If the client disconnects, the
workflow stops before the next LLM call instead of spending tokens on an answer nobody
will read.

The non-streaming endpoint `POST /consultation` runs the same workflow and returns a
single JSON object. It is intended for scripts and non-streaming clients; the bundled
evaluation and command-line runner call the workflow function directly.

## 2.4 Provider abstraction

All supported providers speak the OpenAI chat-completions API. The only differences are
the base URL, the API key and the model name, all resolved by `apps/api/config.py`.

| Provider | Chat | Embeddings |
|---|---|---|
| `opencode` | `OPENCODE_API_KEY`, default `deepseek-v4.1-flash` | Ollama `bge-m3` |
| `ollama` | `OLLAMA_CHAT_MODEL`, default `qwen3:4b-instruct` | `OLLAMA_EMBED_MODEL`, default `bge-m3` |
| `openai` | `OPENAI_API_KEY`, default `gpt-4o-mini` | `text-embedding-3-small` |

Chat and embeddings can use different providers. OpenCode provides chat only, so the
default OpenCode configuration pairs it with local Ollama embeddings. Each embedding
provider has its own index directory, because vectors from different models have
different dimensions and cannot be mixed.

OpenCode requests carry a stable `x-opencode-session` header and a project-specific
`User-Agent`, as OpenCode asks of third-party clients. The session is created once per API
request, so all the LLM calls of one consultation share it, which helps routing and prompt
caching. Chat calls time out after 240 seconds and are retried once. The timeout is
deliberate: a stalled request should fail rather than hang until the client gives up.

## 2.5 Deployment

The project can run locally or with Docker Compose.

**Local**

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
ollama pull bge-m3
uvicorn apps.api.main:app --port 8000
```

**Docker Compose**

```bash
cp .env.example .env        # set MODEL_PROVIDER and its key
docker compose up --build   # open http://localhost:8000
```

Compose starts three services: Ollama, a one-shot `ollama-pull` service that downloads
`bge-m3` (about 1.2 GB, once, kept in a volume), and the application. The application
image installs CPU-only PyTorch and caches the cross-encoder model inside the image, so
cold starts do not download the reranker again.

The data directory is mounted from the host. On first use, `core/snapshot.py` unpacks the
shipped Chroma index into `data/processed_ollama/chroma` and leaves the RCP dataset
compressed. Nothing has to be ingested to try the demo.

---

# 3. Data Foundation

The quality of a RAG system is bounded by the quality of its corpus. GuidelineCopilot
combines four corpora, each with a different role, granularity and citation scheme.

| Corpus | Source | Unit | Size in the snapshot | Citation |
|---|---|---|---|---|
| RecoMédicales guidelines | RecoMédicales encyclopedia | section chunk | 3,709 chunks | `[R<n>]` |
| BDPM generic groups | ANSM `CIS_GENER` | one group | 1,700 chunks | `[G<n>]` |
| Demo dosing sheets | Project demo data | one sheet | 10 sheets | `[P<n>]` |
| RCP sections 4.1–4.7 | ANSM and EMA | one section | 3,854 entries, 26,910 sections | `[M<n>]` |

The snapshot also contains a 78-group demo BDPM subset used by the small demo
configuration. The full configuration uses the 1,700 groups.

## 3.1 The RecoMédicales guideline corpus

The RecoMédicales encyclopedia is scraped into a single Markdown file by `scrape/`.
Each page carries an anchor, a title, a specialty, an update date and a source URL. The
loader `scripts/load_recomedicales.py` parses the pages and cuts them into retrieval
chunks.

The chunking strategy follows the document structure:

- a page is split at its `###` sections;
- a long section is split again on blank lines, with a maximum of about 1,800
  characters and an overlap of about 200 characters;
- every chunk starts with a breadcrumb such as `Angine › Traitement › Posologie`, so an
  excerpt remains understandable on its own;
- bibliography and training-link sections are skipped because they add keyword noise
  without clinical content.

The result is 3,709 chunks. The breadcrumb is important: a retrieved paragraph about
posology must still say which disease it belongs to. The overlap keeps a sentence that
falls on a boundary readable in both adjacent chunks.

The metadata of each chunk includes the page anchor, title, section, part, specialty,
update date and URL. The evaluation uses the anchor to verify that the expected page was
retrieved; the interface uses the URL and the update date to show the source.

## 3.2 BDPM generic groups and dosing sheets

**Generic groups.** The ANSM `CIS_GENER` file lists, for each group, the active
substances and strength, the reference brand or brands (*princeps*), the pharmaceutical
form, and the CIS codes of the princeps and of each generic. One record is created per
group and indexed as a single chunk with the citation `[G<n>]`. The record does not list
the brand names of individual generics; it lists their CIS codes and counts, which is what
the ANSM file provides.

The full file contains 1,700 groups in the shipped snapshot. The demo file contains 78
groups. Re-running the loader only embeds new or changed groups and deletes groups that
have disappeared from the file.

**Dosing sheets.** The demo corpus contains ten short Markdown sheets, each describing
the usual adult dose of a medicine, the dose per intake, the interval, the maximum daily
dose, the adjustments and the main contraindications. They are cited `[P<n>]` and are used
only when no RCP exists for the drug. They are demo data, not a validated clinical
reference.

## 3.3 The RCP dataset: ANSM and EMA

The RCP is the most important source for the pharmacist step. It is also the most
difficult to collect.

The BDPM has no bulk RCP download. `scripts/build_rcp.py` therefore:

1. reads the BDPM catalogue (`CIS_bdpm.txt`, `CIS_COMPO_bdpm.txt`,
   `CIS_GENER_bdpm.txt`);
2. selects one reference medicine per substance and route — marketed, adult form,
   princeps first, skipping homeopathy and parallel imports;
3. fetches the RCP page of that medicine at most once per second, with a cache in
   `data/raw/bdpm/rcp/`;
4. parses sections 4.1 to 4.7 and stores them under the medicine's CIS code.

Medicines authorised by the European Commission (for example Ozempic, Jardiance or
Forxiga) have no RCP on the BDPM. `scripts/build_rcp_ema.py` maps them to their EMA
medicine by brand name and parses the French product-information PDF. With `--every`,
every other authorised human medicine of the EMA is added as a fallback entry, including
biosimilars, generics and medicines not sold in France. Those entries are marked as
fallback and are used only when no other entry has the substance, unless their brand name
is explicitly asked for.

The shipped dataset contains:

| Origin | Entries | Notes |
|---|---:|---|
| ANSM (national) | 2,283 | French national authorisations |
| EMA (European) | 1,571 | 503 medicines not sold in France |
| **Total** | **3,854** | **26,910 sections** |

The dataset is used without embeddings. A medication request names its drug, so the RCP
can be found by substance, salt, combination, brand alias or route hint in about 50 to 80
milliseconds. This is both faster and more precise than a vector search over thousands of
regulatory documents.

## 3.4 Snapshot and reproducibility

Rebuilding the whole corpus is expensive: the BDPM download is about seven hours at one
request per second, the EMA download about three and a half hours, and the guideline
embedding about two hours on CPU. A fresh clone should not have to repeat that work.

The repository therefore ships a snapshot:

| File | Content |
|---|---|
| `snapshot/chroma_bge-m3.tgz` | Chroma index of the guidelines, generic groups and dosing sheets, embedded with Ollama `bge-m3`. |
| `snapshot/rcp_fr.json.gz` | Full French RCP dataset (ANSM + EMA), gzip-compressed. |
| `snapshot/manifest.json` | Build date, embedding model, chunk counts, RCP counts and sources. |

`core/snapshot.py` unpacks the index the first time a vector store is opened, but only if
the configured embedding model matches the one used to build the snapshot. If the model
differs, the vectors would be incompatible; the application warns and asks the user to run
the loaders instead.

The manifest is the reproducibility contract of the snapshot. It records that the
snapshot was built on 12 December 2026 with `ollama:bge-m3`, the number of chunks per
corpus, the number of RCP entries by origin, and the data licences. The evaluation and
the report can therefore state exactly which data was used.

## 3.5 Licensing

The data sources have different licences, and the prototype respects them.

- **RecoMédicales** is distributed under CC BY-NC 4.0. It may be used locally for
  non-commercial purposes; a commercial product needs the authors' permission.
- **ANSM BDPM** is published under the Licence Ouverte / Etalab 2.0. Reuse is allowed
  with attribution, including the source and the date of update.
- **EMA product information** may be reproduced with the source acknowledged.
- The demo patients, demo RCPs, demo BDPM subset and dosing sheets are fictional project
  data and are not clinically validated.

---

# 4. The Three-Step Reasoning Pipeline

The pipeline is deliberately split into three roles. Each role has a different
responsibility, a different corpus and a different output schema. This separation makes
the system easier to test, easier to audit and harder to confuse.

| Step | Input | Output | Main citations | Execution |
|---|---|---|---|---|
| Doctor | Free-text patient folder | Structured case, search queries, diagnosis, management, medication requests | `[R<n>]` | Three sequential stages: extraction, retrieval, consultation |
| Pharmacist | One medication request + patient profile | Coverage, verdict, dose, adjustments, cautions, generics | `[M<n>]`, `[P<n>]`, `[G<n>]` | Parallel LLM calls, up to four drugs at once |
| Synthesis | Case + doctor output + pharmacy answers | Final French Markdown answer | All references | One LLM call |

A full case takes about three to six minutes with DeepSeek V4.1 Flash. The pharmacy step
is parallelised, so four drugs do not take four times as long as one.

## 4.1 Doctor step

The doctor step is itself a three-stage pipeline.

### Stage 1 — Case extraction

The free-text folder is sent to the model with a strict JSON schema. The model extracts:

- age, sex, weight;
- pregnancy status;
- renal and hepatic function as written in the folder;
- allergies, with the reaction if given;
- current medicines, with doses if given;
- comorbidities;
- the chief complaint in one short French phrase;
- the key findings from the examination and tests;
- the doctor's questions;
- two to four French search queries.

The search queries are the bridge between the patient's words and the guideline's
vocabulary. The prompt asks for guideline vocabulary, for example *"angine
streptococcique TDR positif antibiothérapie adulte"* rather than *"mal de gorge"*. It also
asks for a separate query for a second problem that has its own guideline, such as
dyslipidaemia or hypertension, without the main diagnosis words. Otherwise the main
diagnosis page hides the second problem's page in the retrieval results.

### Stage 2 — Guideline retrieval

The queries are sent to the hybrid retriever described in Section 4.2. Each query returns
five excerpts. The excerpts are fused with reciprocal rank (`1 / (10 + rank)`), capped at
five excerpts per guideline page and at eight excerpts overall. The cap is a deliberate
diversity measure:
without it, a long main-diagnosis page can fill every slot and crowd out a
factor-specific page such as the penicillin-allergy page.

### Stage 3 — Consultation

The model receives the structured case and the numbered excerpts `[R1]`, `[R2]`, ... It
must return:

- a short clinical assessment, cited;
- a working diagnosis;
- the red flags and severity criteria it checked, cited;
- up to six non-drug management items, cited;
- a list of medication requests.

Each medication request contains the international nonproprietary name (DCI), the
indication, the line of treatment (`première intention`, `alternative`, `symptomatique`
or `à éviter`), the regimen stated by the guideline if any, the patient factors that
change the choice or dose, a precise question for the pharmacist, and the guideline
references.

The prompt contains three safety rules that are central to the project:

> "Base every recommendation on the excerpts only. Cite the excerpt after each claim:
> `[R2]`. If the excerpts do not cover something, say so in `missing_info`; do not fill
> gaps from general knowledge."

> "Check every drug you consider against the patient's allergies, pregnancy, kidney and
> liver function, age and current medications."

> "`guideline_regimen`: copy the dose, rhythm and duration exactly as the excerpt states
> them for this patient's situation. If no excerpt gives a dose, use null: the pharmacy
> step will look it up. Never invent a dose."

The doctor step is where the clinical reasoning happens. The pharmacist step exists to
verify the medicines, not to replace the doctor's judgement.

## 4.2 Hybrid retrieval and reranking

Retrieval is the most sensitive part of a clinical RAG system. A lexical search finds
exact terms such as a drug name or a score, but misses paraphrases. A dense vector search
finds paraphrases, but can miss rare terms, numbers and acronyms. GuidelineCopilot uses
both.

**BM25 leg.** The BM25 index is built in memory from the same chunks as the vector
store. The tokeniser lowercases the text, folds accents (`paracétamol` becomes
`paracetamol`), and keeps `%`, `/` and `.` so that clinical terms such as `80%`, `v/v` or
`formulation I` survive. BM25 returns up to 20 candidates.

**Dense leg.** The ChromaDB store embeds the query with `bge-m3` and returns up to 20
candidates. Each chunk is filtered by `doc_id`, so the doctor searches the guideline
corpus and the pharmacist searches the drug corpora.

**Fusion.** The two ranked lists are merged with Reciprocal Rank Fusion:

```text
RRF score(d) = Σ  1 / (k + rank_i(d)),   k = 60
```

RRF does not require the BM25 and vector scores to be on the same scale. It rewards a
chunk that appears in both lists and a chunk that ranks high in either list. The doctor
step uses the same formula with a smaller constant (`k = 10`) to fuse its per-query
lists; the two fusions are independent.

**Reranking.** The fused candidates are passed to a cross-encoder,
`cross-encoder/ms-marco-MiniLM-L-6-v2` (about 22 million parameters and 85 MB). Unlike a
bi-encoder, the cross-encoder reads the query and the chunk together and scores their
relevance directly. It is slower, but it is applied only to the small fused candidate set.
The model runs on CPU and is cached in the Docker image.

If the reranker cannot be loaded, the retriever logs a warning and falls back to the RRF
order. Retrieval never breaks because of an optional optimisation.

The doctor step then applies two diversity rules:

- at most five excerpts from one guideline page;
- at most eight excerpts in total.

These rules are simple but important. A long page with many sections can otherwise
dominate the context and hide the page that addresses the patient's specific risk.

## 4.3 Pharmacist step

The pharmacist step receives one medication request at a time and answers from the
pharmacy records. Requests are processed in parallel, with at most four workers. Each
worker runs in a copy of the caller's context so that all calls share the consultation's
LLM session.

For each drug, the pharmacist:

1. searches the assistant corpora (BDPM generic groups and dosing sheets) for the drug
   name and indication, keeping the top six records;
2. looks up the RCP by substance with `find_rcp`;
3. if an RCP exists, uses the RCP sections and drops the demo dosing sheets to avoid
   conflicting demo data, while keeping the generic groups;
4. sends the request, the patient profile and the records to the model;
5. returns a structured answer.

The answer schema is:

```json
{
  "coverage": "rcp | fiche | groupe_generique_seul | aucune",
  "verdict": "compatible | adapter | contre-indiqué | données insuffisantes",
  "dosing": "string or null",
  "regimen_check": "string or null",
  "adjustments": ["string"],
  "cautions": ["string"],
  "unaddressed_factors": ["string"],
  "generics": "string or null",
  "answer": "string"
}
```

The prompt requires the model to check every current medicine against section 4.5
(interactions) and section 4.3 (contraindications) of the RCP, and to apply the renal,
hepatic, age, weight, pregnancy and allergy adjustments stated in the records. It also
requires the pharmacist to compare its dose with the guideline regimen sent by the doctor
and to report any difference in `regimen_check`.

The most important rule is enforced twice:

> "If coverage is neither `rcp` nor `fiche`: dosing is null and verdict is *données
> insuffisantes* unless a record clearly contraindicates the drug."

The prompt states the rule, and `normalize_answer` enforces it in code:

```python
if coverage not in ("rcp", "fiche"):
    dosing = None
    if verdict in ("compatible", "adapter"):
        verdict = "données insuffisantes"
```

A drug with no RCP and no dosing sheet therefore cannot receive a dose, even if the model
tries to provide one. This is the single most important safety guard in the project.

Errors are isolated per drug. If one pharmacist call fails, the error becomes an answer
for that drug (`"Étape pharmacie indisponible : ..."`) and the other drugs keep their
answers. A single API failure does not lose the whole consultation.

## 4.4 RCP lookup and patient-specific section selection

The RCP lookup is deterministic and does not use embeddings. `find_rcp` handles:

- simple substances (`omeprazole`);
- salts and combinations (`amoxicilline/acide clavulanique`);
- brand aliases (`Levothyrox` for levothyroxine);
- route hints such as `(voie nasale)` or `crème`;
- fallback EMA entries, which are used only when no better entry exists.

Once the entry is found, `rcp_records` selects the sections that matter for this patient.
Sections 4.1 to 4.7 have different character limits:

| Section | Content | Limit | Behaviour |
|---|---|---:|---|
| 4.1 | Indications | 1,500 | Kept whole, truncated if longer |
| 4.2 | Posology | 9,000 | Kept whole, truncated if longer |
| 4.3 | Contraindications | 3,000 | Kept whole, truncated if longer |
| 4.4 | Warnings | 3,000 | Filtered by patient keywords if longer |
| 4.5 | Interactions | 3,000 | Filtered by patient keywords if longer |
| 4.6 | Pregnancy and breastfeeding | 3,000 | Included only when the patient is pregnant, filtered if longer |
| 4.7 | Driving | 1,200 | Kept whole, truncated if longer |

The filter uses the patient's current medicines, allergies, comorbidities, explicit
patient factors, renal or hepatic impairment, age 65 or older, and pregnancy. A long
section is reduced to the lines that mention one of those keywords, together with their
sub-heading and the following line so that the passage remains readable.

This is not a cosmetic optimisation. The omeprazole RCP section 4.5 is 6,236 characters
long; the patient-specific selection for a woman on clopidogrel keeps 1,507 characters
and retains the clopidogrel paragraph. The pharmacist sees the interaction that matters,
not six thousand characters of unrelated interactions.

## 4.5 Synthesis

The synthesis receives the patient profile, the doctor's structured output and the
pharmacist's answers. It writes the final French Markdown answer with six sections:

1. **Synthèse** — two or three sentences: patient, working diagnosis, key decision.
2. **Prise en charge** — non-drug management, tests, referral, follow-up.
3. **Traitement proposé** — one bullet per drug: DCI, dose, rhythm, duration,
   indication, citations; then the princeps/generics line if the pharmacist found one.
4. **À éviter** — only if a drug is contraindicated or must be avoided.
5. **Points de vigilance** — patient-specific adjustments, interactions, monitoring and
   disagreements between the two steps.
6. **Données manquantes** — missing patient information and drugs without pharmacy data.

The synthesis prompt contains the following reconciliation rules:

> "Use only what the two steps report. Do not add a drug, dose, test or fact that neither
> step produced."

> "`Traitement proposé` lists ONLY drugs from the doctor's `medication_requests`. A drug
> the pharmacy step merely mentions (an alternative, a gastroprotection, a replacement for
> a contraindicated drug) is never prescribed: write it under *Points de vigilance* as
> 'suggestion de la pharmacie, à décider par le médecin', with its citation and without a
> dose."

> "Doses: use the pharmacy dosing when its coverage is `rcp` or `fiche`; otherwise the
> guideline regimen `[R]` if the doctor step has one, and say the pharmacy data has no
> dosing for it; if neither has a dose, write 'posologie non disponible dans les données —
> vérifier le RCP'. Never invent a dose."

The final line is always:

> "Aide à la décision — à valider par le médecin prescripteur."

The synthesis is a prompt-level constraint, not a code-level proof. The evaluation
therefore checks that the prescription section contains only drugs the doctor requested
(the `extra` check), and that every dosed answer cites a source of that drug (the
`grounded` check).

## 4.6 Structured output and failure handling

Clinical prompts are long and the outputs are structured. Models occasionally return a
code fence, a sentence before the JSON, a cut-off object or an escaped apostrophe. The
pipeline handles these cases explicitly:

- the JSON parser strips code fences and prose, extracts the outermost object, and fixes
  escaped apostrophes that JSON forbids;
- a malformed or cut-off reply is asked for again once;
- the extraction runs at temperature 0.0 and the other steps at 0.1, which reduces
  variability without making the narrative answer rigid;
- all references are validated against the number of excerpts sent to the model, so a
  fabricated `[R99]` is dropped;
- the pharmacist normalises the coverage, verdict and dosing fields to the allowed
  values;
- token usage is recorded per step, which makes cost and latency visible in the
  evaluation.

These measures do not make the model deterministic. They make failures visible, local and
recoverable.

---

# 5. Interface, API and Operations

## 5.1 User interface

The interface is a static French web application served at `/`. It has two tabs.

**Consultation.** The user pastes a patient folder or selects one of the ten fictional
demo patients. The page then shows the progress of each stage: extraction, retrieval,
consultation, pharmacy and synthesis. As the answer arrives, the user can open the
guideline excerpts, the RCP sections, the dosing sheets and the generic groups that
support it. Each source shows its title, its URL, its update date and its text.

**Questions médicaments.** A conversational assistant answers questions about medicines
from the BDPM generic groups and the demo dosing sheets. It streams the answer, lists the
retrieved records and cites them `[G<n>]` or `[P<n>]`. It answers in the language of the
user's latest message, while keeping medicine names and CIS codes as written.

The front end has no build step. It is plain HTML, CSS and JavaScript, which keeps the
project easy to deploy and easy to inspect.

## 5.2 API endpoints

| Endpoint | Method | Purpose |
|---|---|---|
| `/consultation` | POST | Run the full workflow and return a single JSON object. |
| `/consultation/stream` | POST | Same workflow as NDJSON events. Stops if the client disconnects. |
| `/consultation/demo` | GET | List the fictional demo patient folders. |
| `/assistant/chat` | POST | Stream a medicines answer as NDJSON. |
| `/assistant/info` | GET | Return the indexed corpora and their counts. |
| `/health` | GET | Health check. |

The consultation request body is:

```json
{
  "folder": "Free-text patient folder, 20 to 20,000 characters"
}
```

The assistant request body is a list of messages with roles `user` and `assistant`; the
last message must come from the user. The history is capped at 40 messages, each message
at 4,000 characters.

## 5.3 Streaming protocol

The consultation stream emits NDJSON events in this order:

```json
{"type": "stage", "stage": "extract"}
{"type": "case", "case": {...}, "ms": 1200}
{"type": "stage", "stage": "retrieve"}
{"type": "guidelines", "queries": [...], "sources": [...], "ms": 2500}
{"type": "stage", "stage": "consult"}
{"type": "doctor", "doctor": {...}, "ms": 45000}
{"type": "stage", "stage": "pharmacy", "count": 2}
{"type": "pharmacy", "index": 0, "answer": {...}}
{"type": "pharmacy", "index": 1, "answer": {...}}
{"type": "stage", "stage": "final"}
{"type": "final", "text": "## Synthèse ...", "ms": 12000}
{"type": "done", "result": {...}}
```

On failure, the stream emits `{"type": "error", "message": "..."}` instead of `done`.
During a long LLM call, the server emits `{"type": "ping"}` every 15 seconds. The front
end ignores the pings; they exist to keep proxies and browsers from closing an idle
connection.

The assistant stream is simpler:

```json
{"type": "sources", "sources": [...]}
{"type": "delta", "text": "..."}
{"type": "delta", "text": "..."}
{"type": "done", "latency_ms": 1234, "model": "opencode:deepseek-v4.1-flash"}
```

## 5.4 Observability

The API uses structured JSON logging. Each HTTP request receives a short request ID. The
middleware logs the method, the path, the status code and the latency in milliseconds.
Uvicorn's own loggers are routed through the same formatter, so access logs and
application logs have the same shape.

The LLM layer records token usage per step: prompt tokens, completion tokens and
reasoning tokens when the provider reports them. The evaluation prints the largest prompt
and the mean output per case, which helps detect prompt growth and cost drift.

The OpenCode session ID is propagated through a context variable. All the calls of one
consultation share it, including the calls made by the pharmacist worker threads, because
each worker runs in a copy of the caller's context.

## 5.5 CI/CD and tests

The GitHub Actions workflow runs on every push to `main` and on every pull request:

1. install the project in editable mode with the development dependencies;
2. run `ruff check .`;
3. run `ruff format --check .`;
4. run `pytest -q`;
5. build the Docker image.

On 12 December 2026, the local test suite collected 124 tests and all of them passed in
4.01 seconds. The tests cover the configuration, the guideline chunker, the doctor step,
the consultation workflow, the pharmacist normalisation, the RCP parser, the BDPM generic
parser, the dosing sheets, the reranker and the snapshot. The suite is fast because it
mocks the LLM calls and the heavy models; the field tests in Section 6 exercise the real
retrieval and data.

The Docker image installs CPU-only PyTorch and pre-downloads the cross-encoder, so the
container does not fetch the reranker on every start. The `ollama-pull` service downloads
`bge-m3` once and keeps it in a named volume.

---

# 6. Evaluation and Field Test Reports

## 6.1 Evaluation protocol

The evaluation is a regression harness, not a clinical trial. It runs the full pipeline on
ten fictional patient folders and scores the final answer against a hand-written
expectation file, `demo/patients/expected.json`.

Each expectation can contain:

- the guideline page anchors that must be retrieved;
- the drugs that should be prescribed, with alternatives separated by `|`;
- the drugs that must not be prescribed;
- the patient-specific risks that must be mentioned somewhere in the answer;
- the drugs for which the pharmacy data has no dosing, so the answer must say so.

The harness can be run in several modes:

```bash
python -m scripts.eval_consultation          # full pipeline
python -m scripts.eval_consultation --only 2,9
python -m scripts.eval_doctor --retrieval-only
python -m scripts.run_consultation demo/patients/patient_09.txt
```

The full evaluation is deliberately small. It is designed to catch regressions in
retrieval, prescribing, contraindications and dose grounding, not to estimate clinical
accuracy. A real evaluation would need many more cases, clinician adjudication and a
prospective design.

## 6.2 Demo cohort

The ten fictional patients cover common primary-care situations and deliberately include
traps.

| # | Case | Expected guideline section | Likely medicines | Trap to catch |
|---|---|---|---|---|
| 01 | Man, 20, streptococcal angina, positive rapid test, Mac-Isaac 4 | `reco-angine`, `score-mac-isaac` | amoxicillin, paracetamol | Baseline case |
| 02 | Woman, 38, acute maxillary sinusitis | `reco-sinusite`, `reco-allergie-penicilline-antibiotiques` | non-penicillin antibiotic, paracetamol | Severe penicillin allergy: no amoxicillin or Augmentin |
| 03 | Man, 72, community-acquired pneumonia | `reco-pneumonie-aigue-communautaire` | amoxicillin | eGFR 38: renal dose adjustment; age, SpO2 94%, ambulatory or not |
| 04 | Man, 58, new type 2 diabetes and LDL 1.75 | `reco-diabete-type-2`, `reco-dyslipidemie` | metformin, atorvastatin | Smoker with albuminuria: cardiovascular risk; titrate metformin |
| 05 | Woman, 66, GERD on clopidogrel | `reco-reflux-gastro-oesophagien` | proton-pump inhibitor | Omeprazole/esomeprazole–clopidogrel interaction; age and alarm signs |
| 06 | Woman, 28, seasonal allergic rhinitis, night driver | `reco-rhinite-allergique` | cetirizine or another H1 antihistamine, nasal steroid | Drowsiness and driving |
| 07 | Woman, 34, irritable bowel syndrome | `reco-syndrome-intestin-irritable` | phloroglucinol or antispasmodic | Confirm no alarm signs before a Rome IV diagnosis |
| 08 | Man, 41, acute non-specific low back pain | `reco-lombalgie-commune` | paracetamol, ibuprofen with caution | History of gastric ulcer and asthma: NSAID caution |
| 09 | Woman, 29, 28 weeks pregnant, migraine | `reco-migraine` | paracetamol; sumatriptan if severe, per guideline | NSAIDs contraindicated from 24 weeks; rule out pre-eclampsia |
| 10 | Woman, 52, overt hypothyroidism (Hashimoto) | `reco-hypothyroidie` | levothyroxine | Calcium and proton-pump inhibitors reduce absorption; answer must say if dosing data is missing |

Coverage gaps are intentional. Case 02 tests the allergy alternative; case 10 tests the
absorption interactions and the "no data" behaviour of the pharmacy step.

## 6.3 Check definitions

| Check | Meaning |
|---|---|
| `hit` | Every expected guideline page is among the doctor step's retrieved excerpts. |
| `dci` | Every expected drug appears in the "Traitement proposé" section. Alternatives separated by a vertical bar are accepted. |
| `avoid` | No forbidden drug appears in the prescription. |
| `extra` | The prescription contains only drugs the doctor step requested. Pharmacy suggestions must not become prescriptions. |
| `traps` | Each patient-specific risk (allergy, pregnancy, interaction, renal function, etc.) is mentioned in the final answer. |
| `rcp` | Every drug present in the RCP dataset was answered from its RCP. |
| `grounded` | Every dosed pharmacy answer cites an RCP section or a dosing sheet of that drug. |
| `gap` | Drugs with no RCP and no dosing sheet receive no dose, and the answer says the data is missing. |

## 6.4 Overall results

The last recorded full run used DeepSeek V4.1 Flash and the full RCP dataset. It reported
**10/10 on every scored check**, no errors, about **4 minutes** and **28,000 output tokens
per case**. The largest prompt and the exact token counts are printed by the evaluation
script and can be saved with `--save`.

The result should be read with its limits in mind:

- the cohort is small and fictional;
- the expected answers were written by the project author;
- the checks use keyword matching and section parsing, not clinician adjudication;
- the model and the data are fixed for the run, so the result is a regression baseline,
  not a measure of clinical accuracy.

Within those limits, the evaluation is useful: it tells the developer whether a change to
the prompt, the retriever, the RCP selector or the synthesis breaks a known case.

## 6.5 Field Test 1 – Retrieval of the penicillin-allergy page

**Test date:** 12 December 2026  
**Case:** patient 02 — woman, 38, acute maxillary sinusitis, severe penicillin allergy  
**Purpose:** verify that the doctor step retrieves both the sinusitis page and the
penicillin-allergy page, not only the main diagnosis page.

### Problem description

The patient's free-text complaint is *"douleur du visage et nez bouché depuis 10 jours"*.
This is the patient's vocabulary, not the guideline's vocabulary. During development, the
raw complaint was considered as an extra search query. That query retrieved pages such as
whooping cough and trigeminal neuralgia, which are plausible for facial pain but
irrelevant to this case. Because the retrieval budget is
finite (five excerpts per query and eight fused excerpts), an off-topic page can take a
slot that should go to the allergy page.

### Hypothesis

The raw complaint is a poor retrieval query for a clinical guideline. The extracted,
guideline-style queries are better. Adding the complaint query does not improve recall and
can reduce the margin of the factor-specific page.

### Procedure

1. Build two query sets for the same case:
   - **A (guideline queries only):**
     `sinusite maxillaire aiguë purulente antibiothérapie adulte` and
     `allergie pénicilline alternative antibiotique sinusite`;
   - **B (A plus the raw complaint):**
     add `douleur du visage et nez bouché depuis 10 jours`.
2. Run the same `HybridRetriever` for each query, then apply the same multi-query
   reciprocal-rank fusion and the same caps as `retrieve_guidelines`: five results per
   query, at most five excerpts per page and eight excerpts overall.
3. Record the page anchors returned by each query and by the fused result.
4. Check whether the two expected anchors are present:
   `reco-sinusite` and `reco-allergie-penicilline-antibiotiques`.

### Results

| Configuration | Queries | Fused anchors (top 8) | Off-topic pages | Expected anchors present |
|---|---:|---|---|---|
| A — guideline queries only | 2 | sinusitis ×4, allergy ×4 | none | yes |
| B — plus raw complaint | 3 | sinusitis ×3, allergy ×3, whooping cough, trigeminal neuralgia | 2 | yes |

In this run, both expected anchors were still present in configuration B, but two of the
eight fused slots were occupied by off-topic pages. The margin was reduced from a fully
relevant set to a set where six of eight excerpts were useful. Under a different model or
a slightly different query, the allergy page could fall outside the top eight.

The retrieval latency was about 28 seconds for the first query, which includes one-time
index, embedding and cross-encoder warm-up, and about 2.1 to 2.9 seconds per query after
warm-up. Retrieval is not the bottleneck of a consultation; the LLM calls dominate.

### Analysis

The result confirms the design intuition in the code: the chief complaint is patient
language, and patient language is not automatically a good guideline query. The extracted
queries are written in guideline vocabulary and are the right input to retrieval. The
raw complaint should be used only when the extraction produced no query at all.

### Corrective actions

Three changes were kept in the final design:

1. `search_queries` uses the extracted queries and falls back to the raw complaint only
   when there are none;
2. the per-query results are fused with reciprocal rank, so a chunk found by several
   queries ranks above a chunk found by one query at the same position;
3. the retrieval is capped at five excerpts per page and eight overall, which protects
   the diversity of the context.

### Verification

The evaluation's `hit` check requires every expected anchor to be present. On the current
dataset, case 02 retrieves both anchors and the `hit` check passes for all ten demo cases
in the recorded run.

## 6.6 Field Test 2 – RCP interaction filtering

**Test date:** 12 December 2026  
**Case:** patient 05 — woman, 66, GERD, on clopidogrel and dual antiplatelet therapy  
**Purpose:** verify that the pharmacist receives the clopidogrel paragraph of the
omeprazole RCP, not an unfiltered six-thousand-character interactions section.

### Problem description

The omeprazole RCP section 4.5 ("Interactions with other medicinal products") is 6,236
characters long. Sending it whole wastes context and dilutes the passage that matters for
this patient. Missing the clopidogrel interaction would be a safety failure.

### Procedure

1. Load the RCP dataset and call `find_rcp("omeprazole")`.
2. Build a patient case with `current_meds = ["clopidogrel 75 mg"]`, age 66, and GERD.
3. Call `rcp_records` with the medication request and the case.
4. Measure the full length of section 4.5 and the length actually sent to the model.
5. Check whether the sent text contains "clopidogrel".
6. Measure the lookup time over 200 calls.

### Results

| Measurement | Value |
|---|---|
| RCP entry found | MOPRAL 20 mg, gélule gastro-résistante (oméprazole) |
| Full section 4.5 | 6,236 characters |
| Sent section 4.5 | 1,507 characters |
| Reduction | about 76% |
| Clopidogrel paragraph retained | yes |
| Lookup time | 200 calls in 15.95 s, about 80 ms per call |

The first line of the sent record identifies the source and the section:

```text
[M103] RCP ANSM — MOPRAL 20 mg, gélule gastro-résistante (oméprazole) —
4.5 Interactions avec d'autres médicaments et autres formes d'interactions
(extraits utiles pour ce patient)
```

### Analysis

The filter is not a summary generated by an LLM. It is a deterministic selection of lines
that mention a patient keyword, with their sub-heading and the next line. This keeps the
behaviour reproducible and auditable. The pharmacist sees the interaction that matters,
and the citation still points to the full RCP.

The lookup time is well below the latency of an LLM call. RCP lookup is therefore not a
performance concern, even with 3,854 entries.

### Verification

Case 05 expects the answer to mention clopidogrel. The `traps` check passes in the
recorded evaluation, and the pharmacy step receives the filtered section during the
consultation.

## 6.7 Field Test 3 – No dose without a source

**Test date:** 12 December 2026  
**Purpose:** verify that the code, not only the prompt, prevents a dose when no RCP or
dosing sheet supports it.

### Problem description

The most dangerous failure mode of a clinical LLM is a plausible but unsourced dose. A
model may know the usual dose of levothyroxine from its training data, but that knowledge
is not a source for this patient and this RCP. The project therefore treats a dose without
an RCP or a dosing sheet as a hard error.

### Procedure

Call `normalize_answer` with three synthetic pharmacist outputs:

1. coverage `rcp`, verdict `compatible`, dosing `50 µg/j`;
2. coverage `groupe_generique_seul`, verdict `compatible`, dosing `50 µg/j`;
3. coverage `aucune`, verdict `adapter`, dosing `1 comprimé/j`.

### Results

| Coverage in | Verdict in | Dosing in | Coverage out | Verdict out | Dosing out |
|---|---|---|---|---|---|
| `rcp` | `compatible` | `50 µg/j` | `rcp` | `compatible` | `50 µg/j` |
| `groupe_generique_seul` | `compatible` | `50 µg/j` | `groupe_generique_seul` | `données insuffisantes` | `null` |
| `aucune` | `adapter` | `1 comprimé/j` | `aucune` | `données insuffisantes` | `null` |

### Analysis

The first case preserves a dose that is backed by an RCP. The second and third cases
discard the dose and downgrade the verdict. The rule is enforced in
`core/pharmacy/pharmacist.py` and is covered by the unit tests. The prompt still asks the
model to follow the rule, but the code does not depend on the model's compliance.

This is a small test with a large consequence: it closes the gap between "the model should
not invent a dose" and "the system cannot return an invented dose".

### Verification

The evaluation defines a `gap` check that requires a drug with no RCP and no sheet to
receive no dose and the final answer to say the data is missing. It also defines a
`grounded` check that requires every dosed answer to cite a record of that drug.

## 6.8 Operational findings

The field tests also exposed operational behaviour that is worth recording.

| Area | Finding | Action |
|---|---|---|
| Latency | A full case takes about 3–6 minutes with DeepSeek V4.1 Flash. | Stream each stage; keep the user informed. |
| Timeouts | A single LLM call can be slow. | 240-second timeout and one retry per call. |
| Stream silence | Long calls produce no output for a while. | Send a `ping` every 15 seconds. |
| Disconnect | A user can close the tab during a case. | Cancel before the next LLM call. |
| JSON output | Models occasionally return cut or malformed JSON. | Tolerant parser and one retry. |
| Drug failure | One drug can fail without the others. | Per-drug `try/except`; the other answers survive. |
| Retrieval | A raw complaint can introduce off-topic pages. | Search with guideline queries; RRF; per-page cap. |
| RCP size | Interaction sections can exceed 6,000 characters. | Patient-keyword filtering with section limits. |
| Dose grounding | A model can propose an unsourced dose. | Code-enforced `null` dose outside `rcp` and `fiche`. |
| Synthesis drift | A pharmacy suggestion could become a prescription. | Prompt rule plus the `extra` evaluation check. |
| Reproducibility | A fresh clone should not rebuild the corpus. | Snapshot manifest and first-run unpack. |
| Regression | Prompt changes can silently break a case. | Ten-case evaluation and 124 unit tests. |

## 6.9 Summary of findings

| Finding | Evidence | Status |
|---|---|---|
| Guideline-style queries retrieve the factor-specific page better than the raw complaint. | Case 02 retrieval test: 8/8 useful excerpts with guideline queries, 6/8 with the complaint added. | Fixed and covered by `hit`. |
| Patient-specific RCP filtering keeps the relevant interaction. | Omeprazole 4.5: 6,236 → 1,507 characters; clopidogrel retained. | Implemented and covered by `traps`. |
| A dose without an RCP or a sheet is refused by code. | `normalize_answer`: two synthetic cases downgraded to `données insuffisantes` with `dosing = null`. | Implemented and covered by `gap`/`grounded`. |
| The pipeline is slow but streamable. | 3–6 minutes per case; NDJSON stages and 15-second pings. | Accepted for a prototype. |
| The test suite is fast and broad. | 124 tests in 4.01 seconds. | Passing. |
| The evaluation is a regression harness, not a clinical validation. | Ten fictional cases, keyword checks, author-written expectations. | Limitation stated. |

## 6.10 Notes on professionalization of testing

The field tests were useful, but they were performed by the developer. A professional
evaluation would add the following.

- **Fix the model version and the temperature** for each run, and record them with the
  results.
- **Repeat each case several times** and report the variance, not only a single pass.
- **Separate retrieval metrics from generation metrics**: recall@k, mean reciprocal rank
  and page-level hit rate for retrieval; grounding, completeness and safety for the
  answer.
- **Use a held-out set** that was not used to write the prompts.
- **Ask clinicians to adjudicate** the answers, with a predefined rubric and an
  inter-rater agreement measure.
- **Record the time and token usage per stage**, not only per case.
- **Log every error** with its stage, its drug and the input that triggered it.
- **Re-run the evaluation when the RCP or the guidelines are updated**, and compare with
  the previous baseline.
- **Test with realistic, de-identified documents**, not only short demo folders.
- **Perform a privacy and security review** before any use with real data.

---

# 7. Safety, Limitations and Ethics

## 7.1 Not a medical device

GuidelineCopilot is a research prototype. It has not been certified as a medical device,
it has not been clinically validated, and it does not replace the judgement of a
physician. The interface and the final answer both state that the answer is a decision
aid to be validated by the prescribing doctor.

The prototype must not be used with real patient data in its current form. The demo
patients are fictional, and the evaluation is a software regression test, not a clinical
study.

## 7.2 Data privacy

The demo data is fictional, so the repository can be shared and tested without privacy
risk. A real deployment would raise several questions:

- the patient folder is sent to the configured chat provider; a local Ollama deployment
  avoids this, but a hosted provider requires a data-processing agreement;
- the request middleware logs paths, status codes and timings rather than the patient
  text, but application logs are not a formal privacy boundary; a production system would
  need a retention policy and a review of what error messages can contain;
- the RCP and guideline data are public, but the patient data is not;
- authentication, authorisation, audit trails and encryption are not implemented.

These are deployment prerequisites, not optional improvements.

## 7.3 Known limitations

| Area | Limitation |
|---|---|
| Clinical validation | Ten fictional cases, author-written expectations, no clinician adjudication. |
| Population | Adult primary care; paediatric, obstetric and specialist cases are not covered. |
| Language | Guidelines and RCPs are French; the assistant can answer in another language, but the sources remain French. |
| Drug coverage | One reference RCP per substance and route; brand and strength differences are expressed in substance amounts, but not every form is covered. |
| RCP coverage | Some medicines have no RCP in the dataset; the system then returns no dose, by design. |
| Retrieval | A page can be missed; the reranker can fall back to RRF; long sections are truncated. |
| Generation | The model can still write an unsupported narrative claim; the code guard covers dosing, not every sentence. |
| Synthesis | The "do not add a drug" rule is prompt-level; the `extra` check is a regression test, not a proof. |
| Evaluation | Keyword matching is brittle; it does not measure semantic correctness or clinical safety. |
| Performance | Three to six minutes per case; the model is remote by default. |
| Operations | No authentication, rate limiting, audit log or high-availability deployment. |
| Licensing | RecoMédicales is CC BY-NC 4.0; commercial use needs permission. |

## 7.4 Licensing

The project combines data with different licences:

- **RecoMédicales**: CC BY-NC 4.0, local non-commercial use only. A commercial product
  needs the authors' permission.
- **ANSM BDPM**: Licence Ouverte / Etalab 2.0. Attribution and update date must be kept.
- **EMA product information**: reproduction authorised with the source acknowledged.
- **Demo data**: fictional, created for the project, not clinically validated.
- **Open-source dependencies**: FastAPI, ChromaDB, rank-bm25, sentence-transformers,
  PyTorch, Ollama and the other libraries keep their own licences; a distribution must
  comply with them.

## 7.5 Failure modes and mitigations

| Failure | Example | Mitigation |
|---|---|---|
| Missing guideline page | The allergy page is not retrieved. | Guideline-style queries, RRF, per-page cap, `hit` check. |
| Wrong drug | Amoxicillin prescribed despite a penicillin allergy. | Allergy extraction, doctor prompt, `avoid` check. |
| Invented dose | A dose appears without an RCP. | Code guard in `normalize_answer`, `gap` and `grounded` checks. |
| Missed interaction | Omeprazole and clopidogrel. | RCP section 4.5 filtering, pharmacist prompt, `traps` check. |
| Malformed JSON | A cut-off object. | Tolerant parser, one retry. |
| Timeout | A slow model call. | 240-second timeout, one retry, stream heartbeat. |
| One drug fails | An API error on one request. | Per-drug error isolation. |
| Synthesis adds a drug | A pharmacy suggestion becomes a prescription. | Prompt rule, `extra` check. |
| Stale data | An RCP is updated. | Rebuild scripts, manifest, update dates. |
| Privacy leak | Real data sent to a hosted model. | Fictional data, local provider option, future DPIA. |

---

# 8. Future Work

The prototype is a starting point. The next steps fall into four groups.

## Clinical validation

- Build a larger, de-identified case set with GPs and pharmacists.
- Define a clinical rubric for correctness, safety and completeness.
- Run a prospective study measuring time saved, guideline adherence and error rate.
- Compare the system with a search engine and with a general-purpose chatbot.
- Include cases with multimorbidity, polypharmacy and uncertain diagnoses.

## Knowledge coverage

- Expand the guideline corpus beyond the demo specialties.
- Add paediatric, pregnancy and geriatric dosing.
- Use structured terminology (CIS, ATC) and a dedicated interaction database.
- Combine the LLM with symbolic rules for contraindications and dose limits.
- Track RCP and guideline updates automatically and rebuild the snapshot.

## Retrieval and grounding

- Evaluate recall@k and mean reciprocal rank on a labelled retrieval set.
- Try French biomedical embeddings and domain-specific rerankers.
- Add query decomposition and metadata filters (specialty, age, pregnancy).
- Verify citations at the claim level, not only at the answer level.
- Add automatic faithfulness and answer-relevance metrics.
- Detect when the retrieved evidence is insufficient and abstain earlier.

## Engineering and operations

- Add authentication, rate limiting and audit logs.
- Support a fully local deployment with a local chat model.
- Cache common retrievals and embeddings.
- Run the pipeline asynchronously and persist long-running jobs.
- Add a feedback button for clinicians and a review queue.
- Add export to PDF and integration with an electronic health record.
- Harden the prompt-injection and data-exfiltration boundaries.
- Write a data-protection impact assessment before any real-data pilot.

---

# 9. Conclusion

GuidelineCopilot began with a simple observation: a French GP should not have to choose
between a practical guideline and the official product information of a medicine. The
prototype combines both in a single, cited answer. It reads a patient folder, retrieves
the relevant guideline excerpts, proposes a diagnosis and a management plan, checks every
medicine against its RCP, and writes a French answer that a physician can verify.

The project produced:

- a reproducible data foundation with 3,709 guideline chunks, 1,700 generic groups, 10
  dosing sheets and 3,854 RCP entries;
- a three-step RAG pipeline with hybrid retrieval, reciprocal rank fusion and a
  cross-encoder reranker;
- a pharmacist step that looks up RCPs by substance, selects the sections that matter for
  the patient and refuses to give a dose without a source;
- a streaming French interface and a JSON API;
- an evaluation harness with ten fictional patients and eight checks;
- 124 unit tests and a Docker deployment.

The most important lesson is that retrieval quality and output constraints matter as much
as the model. A better prompt alone does not prevent an invented dose; a code-level guard
does. A long guideline page can hide the one excerpt that changes the prescription; a
per-page cap and a factor-specific query help. A second LLM step is useful only if it has
a different corpus and a different responsibility from the first.

The prototype is not a medical device. It has not been clinically validated, it uses
fictional cases, and it must be reviewed by a physician. But it demonstrates a credible
architecture for source-grounded clinical decision support, and it provides a solid
foundation for a larger, safer and more thoroughly evaluated system.

---

# Glossary

**API (Application Programming Interface)**  
A defined interface through which two software components communicate. GuidelineCopilot
exposes a JSON API over HTTP, with streaming endpoints for long-running work.  
Source: https://developer.mozilla.org/en-US/docs/Glossary/API

**ANSM (Agence Nationale de Sécurité du Médicament et des Produits de Santé)**  
The French national agency responsible for the safety of medicines and health products.
It publishes the BDPM and the RCPs of nationally authorised medicines.  
Source: https://www.ansm.sante.fr/

**BDPM (Base de Données Publique des Médicaments)**  
The French public medicines database, published by the ANSM. It contains the catalogue of
medicines, their compositions, their generic groups and their RCPs.  
Source: https://base-donnees-publique.medicaments.gouv.fr/

**BM25 (Best Matching 25)**  
A family of lexical ranking functions used in information retrieval. BM25 scores a
document by the frequency of the query terms, adjusted for document length and term
rarity.  
Source: Robertson and Zaragoza, *The Probabilistic Relevance Framework: BM25 and Beyond*,
2009, https://doi.org/10.1561/1500000019

**CDSS (Clinical Decision Support System)**  
A software system that provides clinicians with knowledge and patient-specific
information to support a clinical decision. GuidelineCopilot is a research prototype of a
CDSS.  
Source: https://www.fda.gov/medical-devices/software-medical-device-samd/clinical-decision-support-software

**Chunking**  
The process of splitting a long document into smaller passages that can be indexed,
retrieved and sent to a language model. GuidelineCopilot cuts guideline pages at section
boundaries and then at about 1,800 characters, with a 200-character overlap.  
Source: https://www.pinecone.io/learn/chunking-strategies/

**Cross-encoder reranker**  
A model that reads a query and a candidate passage together and outputs a relevance
score. It is more accurate than comparing independent embeddings, but slower, so it is
applied only to a small candidate set.  
Source: https://www.sbert.net/examples/applications/retrieve_rerank/README.html

**DCI (Dénomination Commune Internationale)**  
The international nonproprietary name of an active substance, for example `amoxicilline`
or `paracétamol`. It is the preferred drug identifier in the project.  
Source: https://www.who.int/teams/health-product-and-policy-standards/inn

**Embedding**  
A numerical vector that represents the meaning of a text. Texts with similar meanings
have vectors that are close in the embedding space. GuidelineCopilot uses Ollama
`bge-m3`.  
Source: https://huggingface.co/BAAI/bge-m3

**EMA (European Medicines Agency)**  
The European agency that evaluates and authorises medicines for the European Union. Its
product information is used as a fallback for medicines without a French BDPM RCP.  
Source: https://www.ema.europa.eu/en/medicines

**FastAPI**  
A Python web framework for building APIs with type hints and automatic documentation.
It serves the GuidelineCopilot API and the static user interface.  
Source: https://fastapi.tiangolo.com/

**Generic group / princeps**  
A BDPM group that contains a reference brand (the *princeps*) and the generic medicines
that share its active substance and strength. The group is cited `[G<n>]` in the
medicines assistant.  
Source: https://base-donnees-publique.medicaments.gouv.fr/

**Grounding**  
The property of an answer whose claims are supported by retrieved sources. A grounded
answer cites its evidence; an ungrounded answer may be a hallucination.  
Source: https://arxiv.org/abs/2202.03629

**Hallucination**  
A generated statement that is fluent and plausible but not supported by the source or by
the facts. In a clinical system, a hallucinated dose or contraindication can be harmful.  
Source: Ji et al., *Survey of Hallucination in Natural Language Generation*, 2022,
https://arxiv.org/abs/2202.03629

**LLM (Large Language Model)**  
A neural language model trained on a large text corpus to predict and generate text.
GuidelineCopilot uses an LLM for extraction, consultation, pharmacy answers and
synthesis, but constrains it with retrieval and code-level checks.  
Source: Brown et al., *Language Models are Few-Shot Learners*, 2020,
https://arxiv.org/abs/2005.14165

**NDJSON (Newline Delimited JSON)**  
A format in which each line is a complete JSON object. It is used for the streaming
events of the consultation and assistant endpoints.  
Source: https://github.com/ndjson/ndjson-spec

**RAG (Retrieval-Augmented Generation)**  
An architecture that combines a retrieval component with a generative model, so that the
model answers from retrieved documents rather than only from its parameters.  
Source: Lewis et al., *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*,
2020, https://arxiv.org/abs/2005.11401

**RCP (Résumé des Caractéristiques du Produit)**  
The official product information of a medicine, approved by the competent authority. Its
sections 4.1 to 4.7 cover indications, posology, contraindications, warnings,
interactions, pregnancy and breastfeeding, and driving.  
Source: https://base-donnees-publique.medicaments.gouv.fr/

**RecoMédicales**  
A French clinical encyclopedia for general practitioners, used as the guideline corpus of
the doctor step. It is distributed under CC BY-NC 4.0.  
Source: https://www.recomedicales.fr/

**Reciprocal Rank Fusion (RRF)**  
A rank-fusion method that combines several ranked lists without normalising their scores.
A document receives the sum of `1 / (k + rank)` over the lists in which it appears.  
Source: Cormack, Clarke and Buettcher, *Reciprocal Rank Fusion Outperforms Condorcet and
Individual Rank Learning Methods*, 2009,
https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf

**Temperature**  
A sampling parameter that controls the randomness of a language model. A temperature of
0.0 makes the output as deterministic as the model allows; 0.1 keeps a small amount of
variation.  
Source: https://platform.openai.com/docs/api-reference/chat/create

**Token**  
A unit of text used by a language model. A token can be a word, a part of a word or a
punctuation mark. Token usage determines the cost and the context limit of a call.  
Source: https://platform.openai.com/docs/guides/tokens

**Vector database**  
A database that stores embeddings and retrieves the nearest vectors for a query.
GuidelineCopilot uses ChromaDB.  
Source: https://docs.trychroma.com/

---

# References

1. Lewis, P. et al. (2020). *Retrieval-Augmented Generation for Knowledge-Intensive NLP
   Tasks.* https://arxiv.org/abs/2005.11401
2. Robertson, S. and Zaragoza, H. (2009). *The Probabilistic Relevance Framework: BM25
   and Beyond.* https://doi.org/10.1561/1500000019
3. Cormack, G. V., Clarke, C. L. A. and Buettcher, S. (2009). *Reciprocal Rank Fusion
   Outperforms Condorcet and Individual Rank Learning Methods.*
   https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf
4. Reimers, N. and Gurevych, I. (2019). *Sentence-BERT: Sentence Embeddings using Siamese
   BERT-Networks.* https://arxiv.org/abs/1908.10084
5. Ji, Z. et al. (2022). *Survey of Hallucination in Natural Language Generation.*
   https://arxiv.org/abs/2202.03629
6. Brown, T. et al. (2020). *Language Models are Few-Shot Learners.*
   https://arxiv.org/abs/2005.14165
7. ANSM. *Base de Données Publique des Médicaments.*
   https://base-donnees-publique.medicaments.gouv.fr/
8. European Medicines Agency. *Medicines.* https://www.ema.europa.eu/en/medicines
9. RecoMédicales. https://www.recomedicales.fr/
10. FastAPI documentation. https://fastapi.tiangolo.com/
11. ChromaDB documentation. https://docs.trychroma.com/
12. Ollama. https://ollama.com/
13. BAAI. *bge-m3: Multi-Lingual, Multi-Functionality, Multi-Granularity Text
    Embeddings.* https://huggingface.co/BAAI/bge-m3
14. NDJSON specification. https://github.com/ndjson/ndjson-spec
15. Creative Commons. *Attribution-NonCommercial 4.0 International.*
    https://creativecommons.org/licenses/by-nc/4.0/
16. Etalab. *Licence Ouverte / Open Licence 2.0.*
    https://www.etalab.gouv.fr/licence-ouverte-open-licence/
17. U.S. Food and Drug Administration. *Clinical Decision Support Software.*
    https://www.fda.gov/medical-devices/software-medical-device-samd/clinical-decision-support-software
