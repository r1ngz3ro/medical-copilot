# GuidelineCopilot

Clinical decision support for French general practitioners. Paste a patient folder; the
app reads it, looks it up in the **RecoMédicales** guidelines, checks every proposed
medicine against its official **RCP** (ANSM or EMA), and drafts a cited answer: diagnosis,
management, prescription, drugs to avoid and points of vigilance. A second tab answers
questions about medicines (usual dosing, princeps and generics). The interface is in French.

> ⚠️ Research prototype. Not a medical device; every answer must be checked by the
> prescribing doctor. Do not enter real patient data: the demo patients are fictional.

## How it works

**Consultation** (`/#consultation`, `core/consultation.py`), three LLM steps:

1. **Doctor** (`core/doctor/consult.py`): extracts the case (age, kidney function,
   pregnancy, allergies, current treatments…) and 2–4 French search queries, runs a hybrid
   search per query over the guidelines (BM25 + vectors, cross-encoder rerank, fused, at
   most 5 excerpts per page, top 8, cited `[R<n>]`), and proposes a diagnosis, management
   and one medication request per drug.
2. **Pharmacist** (`core/pharmacy/pharmacist.py`): answers the requests in parallel from
   the drug's RCP (`[M<n>]`), the BDPM generic groups (`[G<n>]`) and, only for a drug with
   no RCP, the demo dosing sheets (`[P<n>]`). It returns a coverage (`rcp`, `fiche`,
   `groupe_generique_seul`, `aucune`), a verdict (`compatible`, `adapter`,
   `contre-indiqué`, `données insuffisantes`), the dose for this patient and cautions,
   checking every current medicine against the RCP interactions. No RCP or sheet means
   no dose, enforced in code.
3. **Synthesis**: merges both into Markdown (Synthèse, Prise en charge, Traitement
   proposé, À éviter, Points de vigilance, Données manquantes). It may not add a drug or
   dose neither step produced; a drug the pharmacist merely suggests goes under Points
   de vigilance, never in the prescription.

The UI streams each step as it finishes (`POST /consultation/stream`, NDJSON) and every
citation opens its source. A case takes 3–6 minutes with DeepSeek V4.1 Flash.

**Questions médicaments** (`/`, `core/assistant/chat.py`): a streaming chat over the BDPM
generic groups and the demo dosing sheets, with the same hybrid search and cited records.

### Drug data: RCPs from the ANSM and the EMA

The pharmacist reads sections 4.1–4.7 of the RCP (indications, posology, contraindications,
warnings, interactions, pregnancy, driving). The BDPM has no bulk RCP download, so
`scripts/build_rcp.py` picks one reference medicine per substance and route in the BDPM
catalog (`core/bdpm/catalog.py`: marketed, adult form, princeps first; homeopathy and
parallel imports skipped), fetches its RCP page (at most one request per second, cached)
and parses it (`core/bdpm/rcp.py`). Medicines authorised by the European Commission
(Ozempic, Jardiance, Forxiga…) have no RCP on the BDPM: `scripts/build_rcp_ema.py` maps
them to their EMA medicine by brand name and parses the French product information PDF
(`core/bdpm/ema.py`). With `--every`, every other authorised human medicine of the EMA is
added too (biosimilars, generics, medicines not sold in France, named "(UE, non
commercialisé en France)"); these are fallback entries, used only when no other entry has
the substance or their brand is asked for. Their substances are the BDPM ones when France
sells the medicine, otherwise the EMA's English INN put in French form.

| dataset | RCPs | build |
|---|---|---|
| `snapshot/rcp_fr.json.gz`, national (default) | 2,283 | ~10 min from downloaded pages |
| `snapshot/rcp_fr.json.gz`, EU (EMA) | 1,571 (503 not sold in France) | ~3 min from downloaded texts |
| `demo/rcp_demo.json` | 33 substances of the demo cases | ~1 min |

There is no embedding: `core/pharmacy/rcp_store.py` finds the RCP by substance name
(salts, combinations like `amoxicilline/acide clavulanique`, brand names, route hints like
`(voie nasale)` or `crème`), in ~50 ms. Posology, contraindications and driving are sent
whole; warnings and interactions are cut down to the passages that mention the patient's
medicines, kidney or liver function, age, comorbidities or pregnancy (4.6 only when
pregnant). Drug classes (`iSGLT2`) are not substances and come back as "no data".

## Quickstart

The repo ships its data in `snapshot/` (see `snapshot/manifest.json`): the search index of
the full RecoMédicales guidelines, the BDPM generic groups and the dosing sheets, and the
full French RCP dataset (3,854 RCPs). Nothing to ingest: the index is unpacked into
`data/` the first time it is used (a couple of seconds). You only need a chat provider
key and the `bge-m3` embedding model the index was built with.

```bash
./run.sh            # local: creates .env, .venv, pulls bge-m3 if needed, serves :8000
./run.sh docker     # same with docker compose (or podman compose), Ollama included
```

The first run creates `.env` from `.env.example` and stops: set `MODEL_PROVIDER` and its
key (e.g. `OPENCODE_API_KEY`), run again, open http://localhost:8000. `PORT=9000
./run.sh` changes the port. By hand:

**Docker** (or `podman compose`):

```bash
cp .env.example .env        # set MODEL_PROVIDER and its key, e.g. OPENCODE_API_KEY
docker compose up --build   # open http://localhost:8000
```

Compose starts Ollama next to the app and pulls `bge-m3` on the first run (~1.2 GB,
once, kept in a volume); that download is the only wait.

**Local**:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
ollama pull bge-m3
uvicorn apps.api.main:app --port 8000   # open http://localhost:8000
```

### Rebuilding the data

Only needed to refresh the sources (the BDPM and EMA update their RCPs regularly) or to
change the embedding model:

```bash
# 1. download (resumable, cached in data/raw/; nothing parsed)
python -m scripts.fetch_sources bdpm     # bulk files + every product page, ~7 h at 1 req/s
python -m scripts.fetch_sources ema      # French product information, ~3.5 h

# 2. build
python -m scripts.load_recomedicales                 # guidelines (~3.7k chunks, ~2 h on CPU)
python -m scripts.load_bdpm_gener data/raw/bdpm/CIS_GENER_bdpm.txt --doc-id bdpm_gener
                                                     # only new or changed groups are embedded
python -m scripts.load_posologie                     # demo dosing sheets
python -m scripts.build_rcp --all --cached-only --out data/processed/rcp_fr.json
python -m scripts.build_rcp_ema --every --base data/processed/rcp_fr.json

# 3. repack snapshot/, then commit it
python -m scripts.make_snapshot                      # index and RCPs
python -m scripts.make_snapshot --rcp-only           # RCPs only (index unchanged)
```

New medicines never need the guidelines rebuilt. `fetch_sources` skips what is already
downloaded (`--refresh` fetches it again: the ANSM and EMA also update existing RCPs).
Without `--cached-only`, `build_rcp` downloads the pages it is missing itself.

### Model providers

Every provider speaks the OpenAI API; set `MODEL_PROVIDER` in `.env` to one of:

| provider | chat | key |
|---|---|---|
| `opencode` (default) | `deepseek-v4.1-flash` | `OPENCODE_API_KEY` |
| `openrouter` | `openai/gpt-4o-mini` (set `OPENROUTER_CHAT_MODEL`) | `OPENROUTER_API_KEY` |
| `gemini` | `gemini-2.0-flash` | `GEMINI_API_KEY` |
| `local` | self-hosted Qwen 3.8 27B, `qwen3.8-27b` at `http://localhost:8000/v1` | none |
| `ollama` | `qwen3:4b-instruct` | none |

Each provider also reads `<NAME>_BASE_URL` and `<NAME>_CHAT_MODEL` to override its
defaults. For `local`, point `LOCAL_BASE_URL` at your server (vLLM, llama.cpp, SGLang,
LM Studio and Ollama all expose an OpenAI-compatible `/v1`) and set `LOCAL_CHAT_MODEL` to
the name that server reports. To add a provider, append one `Provider(...)` to
`core/providers.py`.

Embeddings always come from Ollama `bge-m3` (the shipped index was built with it), so
Ollama must run even when chat goes elsewhere; override with `EMBED_PROVIDER`.

Each embedding provider has its own index directory (`data/processed_ollama` for Ollama). OpenCode requests carry a per-request
`x-opencode-session` ID, as OpenCode asks of third-party clients; OpenCode Go is
usage-limited, check its terms. Chat calls time out after `CHAT_TIMEOUT_S` (240 s) and are
retried `CHAT_MAX_RETRIES` times (1); a cut-off JSON reply is asked for again once.
`.env.example` lists every setting.

## API

| endpoint | |
|---|---|
| `POST /consultation` | `{"folder": "..."}` → case, each step's output, final answer, sources, timings, token usage |
| `POST /consultation/stream` | same, as NDJSON events: `stage`, `case`, `guidelines`, `doctor`, `pharmacy`, `final`, `done` or `error` (+ `ping`); stops if the client disconnects |
| `GET /consultation/demo` | the demo patient folders |
| `POST /assistant/chat` | `{"messages": [...]}` → NDJSON: `sources`, `delta`*, `done` or `error` |
| `GET /assistant/info` | indexed corpora and counts |
| `GET /health` | |

## Evaluation

`scripts/eval_consultation.py` runs the ten fictional patients of `demo/patients/` and
scores the final answer against `demo/patients/expected.json`:

| check | meaning |
|---|---|
| hit | every expected guideline page is among the doctor's excerpts |
| dci / avoid | the expected drug is prescribed; no forbidden drug is |
| extra | only drugs the doctor requested are prescribed |
| traps | each patient-specific risk (allergy, pregnancy, interaction…) is mentioned |
| rcp / grounded | every drug in the dataset is answered from its RCP; every dose cites it |
| gap | drugs with no data get no dose, and the answer says so |

Last run (DeepSeek V4.1 Flash, full RCP dataset): **10/10 on every check**, no errors,
~4 min and ~28k output tokens per case.

```bash
python -m scripts.eval_consultation [--only 4,9] [--save out.json]
python -m scripts.eval_doctor [--retrieval-only]          # doctor step only
python -m scripts.run_consultation demo/patients/patient_09.txt
python -m scripts.run_doctor demo/patients/patient_09.txt       # doctor step only
pytest -q && ruff check . && ruff format --check .
```

## Layout

```
apps/api/        FastAPI app and routers (consultation, assistant, health); no business logic
apps/web/        static French UI served at / (no build step)
core/            settings (config), provider registry (providers), LLM/embedding factories (llm), JSON replies (llm_json),
                 shared error and text helpers; imports nothing from apps/
core/doctor/     case extraction, guideline search, doctor step
core/pharmacy/   pharmacist step, RCP lookup and per-patient section selection
core/bdpm/       BDPM catalog, RCP page parser, EMA PDF parser, generic groups
core/assistant/  medicines chat, dosing sheets
core/retrieval/  BM25, Chroma vector store, hybrid search, cross-encoder reranker
scripts/         source downloader, index loaders, RCP builders, snapshot, runners, evals
scrape/          builds the RecoMédicales encyclopedia Markdown
demo/            fictional patients, demo RCPs, demo BDPM subset and dosing sheets
```

## Sources and licences

- **RecoMédicales** (`scrape/recomedicales-encyclopedie.md`): CC BY-NC 4.0, local
  non-commercial use only; a commercial product needs the authors' permission.
- **ANSM, Base de Données Publique des Médicaments**: Licence Ouverte / etalab-2.0;
  every RCP section keeps its URL and "mis à jour le" date.
- **European Medicines Agency**, product information: reproduction authorised with the
  source acknowledged.
- The demo dosing sheets (`demo/posologie_demo.md`) are not clinically validated.
