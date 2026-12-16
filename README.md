# GovAssist document intelligence API

FastAPI application in `govassist/main.py`. The proposal calls for a Python/FastAPI backend; this service now implements the document workflow, accounts and history. The original NestJS project remains separate.

## Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.lock.txt
uvicorn govassist.main:app --host 127.0.0.1 --port 8000 --workers 1
```

Open http://127.0.0.1:8000/docs for OpenAPI. The frontend talks through its same-origin gateway. `.env.example` documents settings; environment variables must be exported by your shell or process manager (this service does not automatically load .env files).

Default data is SQLite + PDFs under `.data/`, ignored by Git. Use `DATABASE_URL=postgresql+psycopg://...` for a new PostgreSQL database. SQLAlchemy `create_all` initializes tables; it does not replace schema migrations for future upgrades. Do not reuse the NestJS database.

Registration always creates a USER role. Promote a registered account locally with `python -m govassist.admin email@example.com`. No public admin-registration route or hard-coded account exists.

## API

| Route | Access | Behavior |
|---|---|---|
| GET /health | Public | Configured retrieval/generation/OCR modes and stored document count; not a live model-readiness probe |
| POST /auth/register, /auth/login | Public, limited | Account/session creation; HttpOnly SameSite cookie |
| GET /auth/me | Signed in | Current account |
| POST /auth/logout | Public | Revoke current session and clear cookie |
| GET /documents | Public / admin | Citizens see searchable PDFs; admins also see processing/error/OCR states |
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
