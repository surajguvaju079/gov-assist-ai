"""Private AI API. Application identities and document publication belong to NestJS."""
import hashlib
import os
import time
import uuid
from urllib.parse import urlsplit
import httpx
from fastapi import APIRouter, Depends, HTTPException, Response
from pydantic import BaseModel, Field
from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session
from .database import DATA_DIR, Chunk, Document, DocumentPage, IndexReceipt, User, get_db
from .pipeline import answer, index_document, retrieve

router = APIRouter(prefix='/internal')
SERVICE_USER_ID = '00000000-0000-4000-8000-000000000001'

class IndexRequest(BaseModel):
    version: int = Field(ge=1)
    title: str = Field(min_length=1, max_length=200)
    source_url: str = Field(max_length=2000)
    department: str = Field(max_length=150)
    language: str = Field(pattern='^(en|ne|mixed)$')
    sha256: str = Field(pattern='^[a-f0-9]{64}$')
    download_url: str = Field(max_length=8000)
    reuse_existing: bool = False

class Question(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    language: str = Field(default='en', pattern='^(en|ne)$')
    limit: int = Field(default=4, ge=1, le=8)
    document_ids: list[uuid.UUID] = Field(max_length=50000)


def checked_id(value):
    try: return str(uuid.UUID(value))
    except ValueError: raise HTTPException(422, 'Invalid document ID.')


def download_pdf(url):
    parsed = urlsplit(url)
    origin = f'{parsed.scheme}://{parsed.netloc}'
    allowed = {v.strip() for v in os.getenv('DOCUMENT_DOWNLOAD_ORIGINS', 'http://127.0.0.1:5000').split(',')}
    if origin not in allowed or parsed.scheme not in ('https', 'http') or parsed.username or parsed.password:
        raise HTTPException(422, 'Document storage origin is not allowed.')
    headers = {}
    if origin == os.getenv('BACKEND_INTERNAL_ORIGIN', 'http://127.0.0.1:5000'):
        # Service credential must never be attached to an S3 signed URL.
        if not parsed.path.startswith('/api/internal/documents/') or not parsed.path.endswith('/file'):
            raise HTTPException(422, 'Invalid backend document path.')
        headers['X-Service-Key'] = os.environ['AI_INTERNAL_SECRET']
    try:
        with httpx.stream('GET', url, headers=headers, timeout=60, follow_redirects=False) as response:
            response.raise_for_status()
            content = bytearray()
            for part in response.iter_bytes():
                content.extend(part)
                if len(content) > 10 * 1024 * 1024: raise HTTPException(413, 'PDF exceeds 10 MB.')
        return bytes(content)
    except httpx.HTTPError:
        raise HTTPException(503, 'Could not download the stored PDF.')

@router.get('/health')
def health(db: Session = Depends(get_db)):
    from .main import health as status
    return status(db)

@router.get('/readiness')
def readiness(response: Response, db: Session = Depends(get_db)):
    from .main import readiness as status
    return status(response, db)

@router.post('/documents/{document_id}/index')
def index(document_id: str, body: IndexRequest, db: Session = Depends(get_db)):
    from .main import document_json, processing_lock
    document_id = checked_id(document_id)
    # A single AI worker serializes OCR/model access. Persist this service's DB and
    # index on a durable volume; application job leases/retries live in PostgreSQL.
    with processing_lock:
        receipt = db.get(IndexReceipt, document_id)
        document = db.get(Document, document_id)
        if receipt and receipt.version > body.version: raise HTTPException(409, 'Superseded document version.')
        if document and receipt and receipt.version == body.version and document.sha256 == body.sha256:
            return document_json(document)
        if body.reuse_existing and body.version == 1 and not receipt and document and document.sha256 == body.sha256 and document.status in ('ready', 'partial_ocr'):
            # Migration may reuse a verified, already indexed legacy snapshot.
            # Ordinary reindex jobs never enable this path.
            snapshots = db.scalar(select(func.count()).select_from(DocumentPage).where(DocumentPage.document_id == document_id))
            chunks = list(db.scalars(select(Chunk).where(Chunk.document_id == document_id)))
            from .embeddings import embedding_identity
            compatible = os.getenv('EMBEDDING_BACKEND', 'lexical') not in ('ollama', 'gemini') or all(c.embedding and c.embedding_model == embedding_identity() for c in chunks)
            if snapshots == document.page_count and document.page_count > 0 and chunks and len(chunks) == document.chunk_count and compatible:
                document.title, document.source_url, document.department, document.language = body.title, body.source_url, body.department, body.language
                db.add(IndexReceipt(document_id=document_id, version=body.version))
                db.commit()
                return document_json(document)
        content = download_pdf(body.download_url)
        if not content.startswith(b'%PDF-') or hashlib.sha256(content).hexdigest() != body.sha256:
            raise HTTPException(422, 'Stored PDF checksum or type does not match.')
        user = db.get(User, SERVICE_USER_ID)
        if not user:
            db.add(User(id=SERVICE_USER_ID, email='indexer@internal.invalid', name='Internal indexer', password_hash='disabled', role='USER'))
            db.flush()
        if not document:
            document = Document(id=document_id, title=body.title, source_url=body.source_url, department=body.department,
                                language=body.language, sha256=body.sha256, uploaded_by=SERVICE_USER_ID)
            db.add(document)
        elif document.sha256 != body.sha256:
            raise HTTPException(409, 'Document content is immutable; upload a new document.')
        document.title, document.source_url, document.department, document.language = body.title, body.source_url, body.department, body.language
        directory = DATA_DIR / 'documents'
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f'{document_id}.pdf'
        temporary = path.with_suffix('.tmp')
        temporary.write_bytes(content)
        temporary.replace(path)
        db.commit()
        index_document(db, document)
        if document.status in ('ready', 'partial_ocr', 'needs_ocr'):
            if receipt: receipt.version = body.version
            else: db.add(IndexReceipt(document_id=document_id, version=body.version))
            db.commit()
        return document_json(document)

@router.delete('/documents/{document_id}', status_code=204)
def remove(document_id: str, db: Session = Depends(get_db)):
    from .main import processing_lock
    document_id = checked_id(document_id)
    with processing_lock:
        if os.getenv('VECTOR_BACKEND', 'sql') == 'chroma':
            from .pipeline import chroma_collection
            chroma_collection().delete(where={'document_id': document_id})
        db.execute(delete(DocumentPage).where(DocumentPage.document_id == document_id))
        db.execute(delete(Chunk).where(Chunk.document_id == document_id))
        db.execute(delete(IndexReceipt).where(IndexReceipt.document_id == document_id))
        db.execute(delete(Document).where(Document.id == document_id))
        db.commit()
        (DATA_DIR / 'documents' / f'{document_id}.pdf').unlink(missing_ok=True)

@router.get('/documents/{document_id}')
def detail(document_id: str, db: Session = Depends(get_db)):
    from .main import document_detail
    return document_detail(checked_id(document_id), User(role='ADMIN'), db)

@router.get('/documents/{document_id}/pages/{page_number}')
def page(document_id: str, page_number: int, db: Session = Depends(get_db)):
    from .main import document_page
    return document_page(checked_id(document_id), page_number, User(role='ADMIN'), db)

@router.post('/query')
def query(body: Question, db: Session = Depends(get_db)):
    started = time.perf_counter()
    try: evidence, mode = retrieve(db, body.question, body.limit, [str(v) for v in body.document_ids])
    except Exception: raise HTTPException(503, 'Retrieval service unavailable.')
    result = answer(body.question.strip(), body.language, evidence, mode)
    result.update(elapsed_ms=round((time.perf_counter() - started) * 1000), query_id=None)
    return result

@router.post('/search')
def search(body: Question, db: Session = Depends(get_db)):
    try: evidence, mode = retrieve(db, body.question, body.limit, [str(v) for v in body.document_ids])
    except Exception: raise HTTPException(503, 'Retrieval service unavailable.')
    return {'results': evidence, 'retrieval_mode': mode}
