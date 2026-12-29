# GovAssist document intelligence API

FastAPI document intelligence service. NestJS now owns application authentication, storage records, jobs and history; this service handles private processing/retrieval. See [the integrated setup and migration guide](../docs/separate-services.md). Legacy account/document endpoints are retained for migration and regression tests, and are disabled in internal-only deployment.

## Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.lock.txt
set -a
source .env
set +a
uvicorn govassist.main:app --host 127.0.0.1 --port 8000 --workers 1
```

In internal-only mode, public docs and legacy routes are blocked. NestJS calls `/internal/*` with `X-Service-Key`; the frontend calls NestJS through its same-origin gateway. `.env.example` documents settings; environment variables must be exported by your shell or process manager (this service does not automatically load .env files).

Default data is SQLite + PDFs under `.data/`, ignored by Git. Use `DATABASE_URL=postgresql+psycopg://...` for a new PostgreSQL database. SQLAlchemy `create_all` initializes tables; it does not replace schema migrations for future upgrades. Do not reuse the NestJS database.

Create/promote application administrators with the NestJS operator command. The older Python account tools apply only to legacy standalone data.

## Private API

All routes require `X-Service-Key` matching `AI_INTERNAL_SECRET`:

- `GET /internal/health`, `/internal/readiness`
- `POST /internal/documents/{id}/index`: immutable content checksum, document version, metadata, approved download URL; processing is synchronous for the external durable worker.
- `DELETE /internal/documents/{id}`: idempotent index/cache deletion.
- `GET /internal/documents/{id}`, `/internal/documents/{id}/pages/{page}`: indexed evidence snapshots.
- `POST /internal/query`, `/internal/search`: require the backend's document-ID allowlist.

Set `AI_INTERNAL_ONLY=true` for separated hosting. `DOCUMENT_DOWNLOAD_ORIGINS` must contain exact permitted storage origins. The index database and DATA_DIR need durable storage; original source PDFs are owned by NestJS/S3. Keep one AI process for the current local model/index coordination.

## Legacy standalone API (migration/regression only)

The following routes are unavailable in internal-only mode. Standalone compatibility requires `AI_INTERNAL_ONLY=false`; do not expose that mode as the new application's backend.


| Route | Access | Behavior |
|---|---|---|
| GET /health | Public | Configured retrieval/generation/OCR modes and stored document count; not a live model-readiness probe |
| POST /auth/register, /auth/login | Public, limited | Account/session creation; HttpOnly SameSite cookie |
| GET /auth/me | Signed in | Current account |
| POST /auth/logout | Public | Revoke current session and clear cookie |
| GET /documents | Public / admin | Citizens see searchable PDFs; admins also see processing/error/OCR states |
| GET /documents/{id} | Same visibility as PDF | Document provenance and page/passage summaries |
| GET /documents/{id}/pages/{number} | Same visibility as PDF | Indexed page snapshot and ordered passages |
| POST /documents | Admin | Multipart title, department, source_url, language, file; starts indexing |
| POST /documents/{id}/reindex | Admin | Retry processing / regenerate embeddings |
| DELETE /documents/{id} | Admin | Remove chunks, vector entries and file |
| GET /documents/{id}/file | Public for indexed docs | Original PDF; append #page=N to inspect citation |
| POST /search | Public | question, language, limit → scored evidence passages |
| POST /query | Public | Same input → answer, evidence, actual modes, elapsed_ms; saves history when signed in |
| GET /history | Signed in | Latest 50 questions belonging to current account |
| DELETE /history | Signed in | Clear current account's questions |
| POST /history/{id}/feedback | Owner | helpful / unhelpful |

Passwords use salted scrypt. Random session tokens are stored only as SHA-256 digests; sessions last 24 hours and revoke on logout. Roles are read from the database for each request. Set `COOKIE_SECURE=true` behind HTTPS. Direct browser writes enforce `FRONTEND_ORIGINS`; the Next.js gateway independently checks Origin. Bind the service privately behind the gateway in deployment.

## Pipeline and modes

1. Admin uploads a PDF with a recorded official HTTPS gov.np source. No source URL is fetched, avoiding arbitrary URL retrieval. The admin must verify the bytes match the source.
2. SHA-256 duplicate check; generated filenames avoid upload path traversal.
3. pypdf extracts text per PDF page. Encrypted PDFs or processing errors become failed. Pages shorter than 20 characters are treated as requiring OCR or lacking useful text.
4. Optional PaddleOCR predicts PDF pages and supplies `rec_texts` for pages with little text. Otherwise the document is `needs_ocr` or `partial_ocr`; searchable digital pages remain available in partial documents.
5. Unicode-normalized text is split into overlapping ~900-character chunks within each page. Page numbers are never guessed from chunk offsets.
6. Default lexical ranking uses term overlap / inverse document frequency with a small English/Nepali glossary. It returns original passages, not an invented answer or translation.
7. With `EMBEDDING_BACKEND=ollama`, `/api/embed` generates BGE-M3 vectors. SQL stores vectors and model identity. Optional `VECTOR_BACKEND=chroma` stores/searches the same vectors in a persistent Chroma collection.
8. With `GENERATION_BACKEND=ollama`, `/api/chat` asks local Qwen for a grounded response in the selected language. Invalid citation IDs or model failure fall back to source excerpts. Citation validation checks identifier integrity, not factual entailment.

Install Ollama separately and pull `bge-m3` and `qwen2.5:1.5b`. Configure the exported variables in `.env.example`, restart, and reindex. `requirements-models.txt` lists optional Python packages. PaddlePaddle itself must be installed using the hardware-specific official instructions; neither OCR nor LLM weights are downloaded automatically.

Adapter references: [Ollama embeddings](https://docs.ollama.com/api/embed), [Ollama chat](https://docs.ollama.com/api/chat), [BGE-M3 model](https://ollama.com/library/bge-m3), [Qwen 2.5 1.5B](https://ollama.com/library/qwen2.5:1.5b), [PaddleOCR pipeline](https://github.com/PaddlePaddle/PaddleOCR/blob/main/docs/version3.x/pipeline_usage/OCR.en.md).

## Evaluation

```bash
python -m unittest discover -s tests -v
python scripts/evaluate.py labelled-questions.jsonl
```

Each JSONL entry has the following shape, using real indexed IDs and human-selected PDF pages:

```json
{"question":"A question supported by your reviewed corpus", "language":"en", "expected":[{"document_id":"actual-id", "page":2}]}
```

The evaluator reports page-level precision/recall and retrieval latency. Human or independently validated evaluation is still required for faithfulness, answer relevance, translation quality and real-world usability. No model-quality scores have been measured or claimed.

The base integration suite uses synthetic two-page PDFs and temporary SQLite databases. Local Ollama, PaddleOCR, ChromaDB and PostgreSQL need separate runtime acceptance testing; controlled adapter tests do not establish live model quality.

## Runtime checks and model setup

`GET /readiness` checks the configured Ollama model list with a short timeout, optional OCR/vector package availability, and how many searchable passages lack embeddings from the configured model. It returns 503 for missing runtime dependencies or passages needing reindexing. Its `runtime_ready` field separates service/model availability from corpus readiness; `corpus.empty` does not pretend that a new library contains evidence. It does not load models or run OCR merely to check readiness.

```bash
python -m govassist.models pull --wait 120
python -m govassist.models check
python -m govassist.models check --probe
```

The last command runs a real embedding and a short synthetic cited-answer check. It is an operational check, not a government-answer or translation-quality evaluation. The explicit pull command skips models already installed. Interrupted/failed pulls exit with an error, so the Compose setup container cannot falsely unblock the API.

Configuration is validated on API startup. Unknown backend modes, Chroma without embeddings, invalid model-service URLs and invalid request timeouts fail explicitly. Inference responses have a size limit. Embedding vectors must have consistent dimensions, finite non-boolean values, and nonzero magnitude. `OLLAMA_KEEP_ALIVE=0` is applied to inference calls by default.

The root `compose.rag.yml` overlay adds CPU Ollama and a model-setup service to the existing PostgreSQL/API configuration. The baseline Compose file remains keyless. See the workspace README for commands.

## Page-level evidence inspection

`GET /documents/{id}` returns document provenance (including the original PDF's SHA-256), page count, a `snapshot_available` flag and page summaries: page position, `indexed` / `needs_ocr` / `not_recorded` state, passage count and indexing timestamp.

`GET /documents/{id}/pages/{number}` returns the normalized full page text saved by the indexing run and ordered `{id, position, content}` passages. These IDs are the same IDs returned in query citations. Invalid page numbers return 404. The endpoints never rerun OCR or re-extract the PDF during review, so evidence inspection reflects the stored index.

The additive `document_pages` table is initialized by `create_all`; existing tables are unchanged. On reindex, page snapshots and chunks are replaced in the same SQL transaction. If processing fails, previous snapshots remain available to administrators, while the failed document is hidden from public detail/page/file routes. Deletion removes page rows along with chunks and the document. This additive table creation is not a substitute for a versioned migration strategy for future schema changes.

Older documents can have chunks without page snapshots. Their pages return `not_recorded`, `text: null`, and the available passages, rather than pretending a full page reconstruction is exact. Reindex populates the snapshots.

## CPU OCR compatibility and memory limits

The tested local CPU configuration uses `OCR_MODEL_VERSION=PP-OCRv5`, `OCR_DEVICE=cpu`, `OCR_ENABLE_MKLDNN=false`, `OCR_CPU_THREADS=2`, and `OCR_DET_MAX_SIDE=960`. The factory passes the acceleration setting to PaddleOCR itself; a Paddle-level environment flag alone does not select PaddleX's inference backend. Disabling MKL-DNN avoids the reproduced PaddlePaddle 3.3.0 oneDNN/PIR conversion crash.

Detection uses a maximum-side resize limit and recognition processes one crop per batch. This avoids the reproduced ~10 GB allocation on an A4 scanned page. Lower `OCR_DET_MAX_SIDE` to 640 if memory remains constrained; reduced resolution can reduce recognition quality. Restart after configuration changes. OCR remains local; downloaded models are reused from the local PaddleX cache.

Processing failures now log their traceback in the AI server and return a user-safe OCR-specific message for acceleration errors, missing dependencies, inference failures and insufficient memory. Provider exception contents are not exposed in the document's public status text.


## Verified CPU OCR environment

The optional `requirements-ocr.lock.txt` captures the Python 3.12/Linux CPU environment verified with PaddlePaddle 3.3.0 and PaddleOCR 3.8.0. It includes base API dependencies. For the same environment:

```bash
.venv/bin/python -m pip install -r requirements-ocr.lock.txt
```

GPU/other-platform installations require the appropriate Paddle runtime. Keep model weights cached on persistent storage, and keep `OCR_ENABLE_MKLDNN=false` for the observed CPU compatibility issue. This does not enable OCR automatically: export `OCR_BACKEND=paddle`, `OCR_LANGUAGE=ne` and the remaining `.env` settings when launching the service.


## Question-specific extractive baseline

The lexical baseline uses Unicode-aware words and small bilingual concept/suffix rules. It retrieves exact sentences or numbered sections from saved page snapshots, rather than returning a whole mixed-topic chunk. Distinguishing section headings keep groups such as Nepali and Indian citizens apart. Results retain real document/page/chunk citations, and multiple sections from one page can be returned. Unsupported queries with no matching evidence return `no-evidence`; requests for absent fee/deadline/duration/age information are rejected conservatively. Existing indexes with page snapshots do not need reindexing for this retrieval change.

This remains a limited lexical/extractive mode: excerpts preserve original OCR mistakes, they are not translated, and the system does not synthesize a fluent answer without a configured generation model. Semantic embeddings/generation remain separate optional runtime choices.

## Gemini generation now, Ollama later

Set these only in `gov-assist-ai/.env` (or its deployment environment):

```dotenv
GENERATION_BACKEND=gemini
GEMINI_API_KEY=
GEMINI_MODEL=gemini-3.8-flash
GEMINI_REQUEST_TIMEOUT=45
GEMINI_MAX_OUTPUT_TOKENS=2048
EMBEDDING_BACKEND=lexical
```

The default model ID follows [Google's stable Gemini 3.8 Flash documentation](https://aistudio.google.com/docs/models/gemini-3.8-flash); set `GEMINI_MODEL` to a model supported by your API project if necessary. The adapter uses the [generateContent REST endpoint](https://aistudio.google.com/api-reference/generate-content/generate-content), so no additional Python SDK is required.

Create a key in [Google AI Studio](https://aistudio.google.com/apikey). From `gov-assist-ai`, save it privately through an interactive terminal:

```bash
.venv/bin/python -m govassist.gemini --configure
set -a
source .env
set +a
.venv/bin/python -m govassist.gemini --probe
```

`--configure` asks for the key without echoing it, atomically updates `.env` with mode 0600, and preserves database/OCR/Ollama settings. `--probe` makes one real, quota-consuming request using synthetic evidence only; it checks generation and citation handling. Neither command prints the key. Stop/restart the existing AI server after exporting `.env`; a running process does not reload changed environment variables automatically. No document reindex is needed when changing generation providers.

Only the question, selected evidence excerpts, document titles/page references and generation instructions are sent to Google. Original PDFs, account records, session cookies and conversation history are not included. Quota/billing and data handling follow your project's [Gemini pricing](https://aistudio.google.com/docs/pricing) and [service terms](https://aistudio.google.com/docs/terms). Keep credentials server-side; the frontend and NestJS do not need the Gemini key.

With no evidence, the AI returns `no-evidence` without contacting Gemini. A successful generated response uses `mode: rag`, retains the original sources, and includes `generation_backend`/`generation_model`. Missing credentials, quota/auth/model errors, blocked or truncated responses, and invalid citation IDs fall back to labelled original excerpts. `/readiness` reports a missing key as not ready; a configured key is not proof of valid remote access or available quota. Citation validation checks identifiers, not whether every generated claim follows from the evidence.

To switch back to local generation later:

```dotenv
GENERATION_BACKEND=ollama
GENERATION_MODEL=qwen2.5:1.5b
```

Start Ollama, install the configured model, and restart the AI service. `python -m govassist.models check`/`pull` now considers only selected Ollama backends and does not require local models when using lexical retrieval plus Gemini. Embeddings remain independently configurable; enabling semantic embeddings requires reindexing, while changing only the generator does not.
