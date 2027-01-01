import hashlib
import hmac
import json
import os
import re
import time
import uuid
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from threading import Lock
from urllib.parse import urlparse
from fastapi import FastAPI, BackgroundTasks, Depends, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sqlalchemy import delete, func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session
from .database import DATA_DIR, Chunk, Document, DocumentPage, LoginSession, QueryRecord, SessionLocal, User, get_db, init_db
from .security import COOKIE, create_session, digest, hash_password, optional_user, public_user, require_admin, require_user, verify_password
from .pipeline import answer, index_document, retrieve, setting
from .runtime import runtime_readiness, validate_configuration
from .embeddings import embedding_identity

@asynccontextmanager
async def lifespan(app):
    validate_configuration()
    if os.getenv('AI_INTERNAL_ONLY', 'false').lower() == 'true' and len(os.getenv('AI_INTERNAL_SECRET', '')) < 32:
        raise ValueError('AI_INTERNAL_SECRET must contain at least 32 characters in internal mode.')
    init_db()
    with SessionLocal() as db:
        for document in db.scalars(select(Document).where(Document.status == 'processing')):
            document.status = 'failed'
            document.detail = 'Processing was interrupted. Retry indexing.'
        db.commit()
    yield

app = FastAPI(title='GovAssist Nepal Document Intelligence', version='0.2.0', lifespan=lifespan)
processing_lock = Lock()
auth_attempts = defaultdict(deque)
auth_lock = Lock()

@app.middleware('http')
async def security_headers(request: Request, call_next):
    secret = os.getenv('AI_INTERNAL_SECRET', '')
    internal_only = os.getenv('AI_INTERNAL_ONLY', 'true' if secret else 'false').lower() == 'true'
    if request.url.path.startswith('/internal/'):
        if len(secret) < 32 or not hmac.compare_digest(request.headers.get('x-service-key', '').encode(), secret.encode()):
            return Response('Service authentication required', status_code=401)
    elif internal_only:
        return Response('Not found', status_code=404)
    # The Next.js gateway enforces same-origin writes. Direct cookie-authenticated
    # browser writes must also originate from an explicitly allowed frontend.
    if request.method not in ('GET','HEAD','OPTIONS') and request.headers.get('origin'):
        allowed = os.getenv('FRONTEND_ORIGINS','http://localhost:3000,http://127.0.0.1:3000').split(',')
        if request.headers['origin'] not in allowed:
            return Response('Origin not allowed', status_code=403)
    response = await call_next(request)
    response.headers['X-Content-Type-Options'] = 'nosniff'
    response.headers['Cache-Control'] = 'no-store'
    return response

def throttle(request, email):
    key = (request.client.host if request.client else 'local', email)
    with auth_lock:
        current = time.monotonic()
        # Keep the development limiter bounded. Use a shared limiter before scaling.
        if len(auth_attempts) > 5000:
            for old in list(auth_attempts):
                if not auth_attempts[old] or auth_attempts[old][-1] < current - 60: del auth_attempts[old]
        values = auth_attempts[key]
        while values and values[0] < current-60: values.popleft()
        if len(values) >= 10: raise HTTPException(429,'Too many attempts. Try again in a minute.')
        values.append(current)

class Register(BaseModel):
    name: str = Field(min_length=1,max_length=100)
    email: str = Field(min_length=3,max_length=254)
    password: str = Field(min_length=12,max_length=128)

class Login(BaseModel):
    email: str = Field(min_length=3,max_length=254)
    password: str = Field(min_length=1,max_length=128)

class Question(BaseModel):
    question: str = Field(min_length=1,max_length=1000)
    language: str = Field(default='en',pattern='^(en|ne)$')
    limit: int = Field(default=4,ge=1,le=8)

class Feedback(BaseModel):
    value: str = Field(pattern='^(helpful|unhelpful)$')

def clean_email(value):
    value = value.strip().lower()
    if not re.fullmatch(r'[^\s@]+@[^\s@]+\.[^\s@]+', value): raise HTTPException(422,'Enter a valid email address.')
    return value

@app.get('/health')
def health(db: Session = Depends(get_db)):
    return {'status':'ok','document_count':db.scalar(select(func.count()).select_from(Document)),
            'embedding_backend':setting('EMBEDDING_BACKEND','lexical'), 'vector_backend':setting('VECTOR_BACKEND','sql'),
            'generation_backend':setting('GENERATION_BACKEND','extractive'), 'ocr_backend':setting('OCR_BACKEND','disabled')}

@app.get('/readiness')
def readiness(response: Response, db: Session = Depends(get_db)):
    result = runtime_readiness()
    searchable = select(func.count(Chunk.id)).join(Document).where(Document.status.in_(['ready', 'partial_ocr']))
    count = db.scalar(searchable)
    semantic = setting('EMBEDDING_BACKEND', 'lexical') in ('ollama', 'gemini')
    compatible = db.scalar(searchable.where(Chunk.embedding.is_not(None), Chunk.embedding != '', Chunk.embedding_model == embedding_identity()))
    missing = count - compatible if semantic else 0
    result['corpus'] = {'chunks': count, 'compatible_embeddings': compatible,
                        'reindex_required': missing, 'empty': count == 0}
    result['runtime_ready'] = result['ready']
    result['ready'] = result['ready'] and missing == 0
    if not result['ready']: response.status_code = 503
    return result

@app.post('/auth/register',status_code=201)
def register(body: Register, response: Response, request: Request, db: Session = Depends(get_db)):
    email = clean_email(body.email)
    throttle(request,email)
    if not body.name.strip(): raise HTTPException(422,'Enter your name.')
    user = User(id=str(uuid.uuid4()),email=email,name=body.name.strip(),password_hash=hash_password(body.password),role='USER')
    db.add(user)
    try: db.commit()
    except IntegrityError:
        db.rollback()
        raise HTTPException(409,'This email is already registered.')
    create_session(db,user,response)
    return public_user(user)

@app.post('/auth/login')
def login(body: Login, response: Response, request: Request, db: Session = Depends(get_db)):
    email = clean_email(body.email)
    throttle(request,email)
    user = db.scalar(select(User).where(User.email == email))
    # Perform password work for unknown users too.
    stored = user.password_hash if user else '0'*32+':'+'0'*128
    if not verify_password(body.password,stored) or not user: raise HTTPException(401,'Invalid email or password.')
    create_session(db,user,response)
    return public_user(user)

@app.post('/auth/admin/login')
def admin_login(body: Login, response: Response, request: Request, db: Session = Depends(get_db)):
    email = clean_email(body.email)
    throttle(request, email)
    user = db.scalar(select(User).where(User.email == email))
    stored = user.password_hash if user else '0'*32+':'+'0'*128
    if not verify_password(body.password, stored) or not user:
        raise HTTPException(401, 'Invalid email or password.')
    if user.role != 'ADMIN':
        raise HTTPException(403, 'Administrator access required.')
    create_session(db, user, response)
    return public_user(user)

@app.get('/auth/me')
def me(user: User = Depends(require_user)): return public_user(user)

@app.post('/auth/logout',status_code=204)
def logout(request: Request,response: Response,db: Session = Depends(get_db)):
    token = request.cookies.get(COOKIE)
    if token:
        db.execute(delete(LoginSession).where(LoginSession.token_hash == digest(token)))
        db.commit()
    response.delete_cookie(COOKIE,path='/')


def document_json(document):
    return {key:getattr(document,key) for key in ['id','title','source_url','department','language','status','detail','page_count','chunk_count','created_at']}

@app.get('/documents')
def documents(user: User | None = Depends(optional_user),db: Session = Depends(get_db)):
    query = select(Document).order_by(Document.created_at.desc())
    if not user or user.role != 'ADMIN': query = query.where(Document.status.in_(['ready','partial_ocr']))
    return [document_json(doc) for doc in db.scalars(query)]


def process(document_id):
    with processing_lock, SessionLocal() as db:
        document = db.get(Document,document_id)
        if document: index_document(db,document)

@app.post('/documents',status_code=202)
async def upload(background: BackgroundTasks,title: str = Form(...,min_length=1,max_length=200),
                 source_url: str = Form(...,max_length=2000),department: str = Form(...,min_length=1,max_length=150),
                 language: str = Form('en'),file: UploadFile = File(...),
                 user: User = Depends(require_admin),db: Session = Depends(get_db)):
    url = urlparse(source_url.strip())
    host = (url.hostname or '').lower()
    if url.scheme != 'https' or not (host.endswith('.gov.np') or host == 'gov.np') or url.username or url.password:
        raise HTTPException(422,'Provide an HTTPS source URL on an official gov.np domain. The source is recorded, not fetched.')
    if language not in ('en','ne','mixed'): raise HTTPException(422,'Choose en, ne or mixed.')
    if not title.strip() or not department.strip(): raise HTTPException(422,'Title and department are required.')
    content = await file.read(10*1024*1024+1)
    await file.close()
    if len(content)>10*1024*1024: raise HTTPException(413,'PDFs are limited to 10 MB.')
    if not content.startswith(b'%PDF-'): raise HTTPException(422,'Upload a PDF document.')
    checksum = hashlib.sha256(content).hexdigest()
    if db.scalar(select(Document).where(Document.sha256 == checksum)): raise HTTPException(409,'This PDF has already been uploaded.')
    document = Document(id=str(uuid.uuid4()),title=title.strip(),source_url=source_url.strip(),department=department.strip(),language=language,sha256=checksum,uploaded_by=user.id)
    directory = DATA_DIR/'documents'
    directory.mkdir(parents=True,exist_ok=True)
    path = directory/f'{document.id}.pdf'
    path.write_bytes(content)
    db.add(document)
    try: db.commit()
    except IntegrityError:
        db.rollback()
        path.unlink(missing_ok=True)
        raise HTTPException(409,'This PDF has already been uploaded.')
    background.add_task(process,document.id)
    return document_json(document)

@app.post('/documents/{document_id}/reindex',status_code=202)
def reindex(document_id: str,background: BackgroundTasks,user: User = Depends(require_admin),db: Session = Depends(get_db)):
    document = db.get(Document,document_id)
    if not document: raise HTTPException(404,'Document not found.')
    if document.status == 'processing': raise HTTPException(409,'Document is already processing.')
    document.status = 'processing'
    db.commit()
    background.add_task(process,document.id)
    return document_json(document)

@app.delete('/documents/{document_id}',status_code=204)
def remove_document(document_id: str,user: User = Depends(require_admin),db: Session = Depends(get_db)):
    with processing_lock:
        document = db.get(Document,document_id)
        if not document: raise HTTPException(404,'Document not found.')
        if document.status == 'processing': raise HTTPException(409,'Wait for processing to finish before deleting.')
        if setting('VECTOR_BACKEND','sql') == 'chroma':
            from .pipeline import chroma_collection
            try: chroma_collection().delete(where={'document_id':document_id})
            except Exception: raise HTTPException(503,'Vector storage unavailable. Retry deletion later.')
        db.execute(delete(DocumentPage).where(DocumentPage.document_id == document_id))
        db.execute(delete(Chunk).where(Chunk.document_id == document_id))
        db.delete(document)
        db.commit()
        (DATA_DIR/'documents'/f'{document_id}.pdf').unlink(missing_ok=True)

def visible_document(db, document_id, user):
    document = db.get(Document, document_id)
    if not document or (document.status not in ('ready', 'partial_ocr') and (not user or user.role != 'ADMIN')):
        raise HTTPException(404, 'Document not found.')
    return document

@app.get('/documents/{document_id}')
def document_detail(document_id: str, user: User | None = Depends(optional_user), db: Session = Depends(get_db)):
    document = visible_document(db, document_id, user)
    snapshots = {page.page: page for page in db.scalars(select(DocumentPage).where(DocumentPage.document_id == document.id))}
    counts = dict(db.execute(select(Chunk.page, func.count(Chunk.id)).where(Chunk.document_id == document.id).group_by(Chunk.page)).all())
    pages = []
    for number in range(1, document.page_count + 1):
        snapshot = snapshots.get(number)
        pages.append({'page': number, 'state': ('needs_ocr' if snapshot.needs_ocr else 'indexed') if snapshot else 'not_recorded',
                      'passage_count': counts.get(number, 0), 'indexed_at': snapshot.indexed_at if snapshot else None})
    return {**document_json(document), 'sha256': document.sha256, 'pages': pages,
            'snapshot_available': len(snapshots) == document.page_count and document.page_count > 0}

@app.get('/documents/{document_id}/pages/{page_number}')
def document_page(document_id: str, page_number: int, user: User | None = Depends(optional_user), db: Session = Depends(get_db)):
    document = visible_document(db, document_id, user)
    if page_number < 1 or page_number > document.page_count:
        raise HTTPException(404, 'Page not found.')
    snapshot = db.get(DocumentPage, (document.id, page_number))
    chunks = db.scalars(select(Chunk).where(Chunk.document_id == document.id, Chunk.page == page_number).order_by(Chunk.position))
    return {'document_id': document.id, 'page': page_number,
            'text': snapshot.content if snapshot else None,
            'state': ('needs_ocr' if snapshot.needs_ocr else 'indexed') if snapshot else 'not_recorded',
            'indexed_at': snapshot.indexed_at if snapshot else None,
            'passages': [{'id': c.id, 'position': c.position, 'content': c.content} for c in chunks]}

@app.get('/documents/{document_id}/file')
def document_file(document_id: str,user: User | None = Depends(optional_user),db: Session = Depends(get_db)):
    document = visible_document(db, document_id, user)
    path = DATA_DIR/'documents'/f'{document.id}.pdf'
    if not path.is_file(): raise HTTPException(404,'Document file unavailable.')
    return FileResponse(path,media_type='application/pdf',filename='government-document.pdf',content_disposition_type='inline')

@app.post('/search')
def search(body: Question,db: Session = Depends(get_db)):
    if not body.question.strip(): raise HTTPException(422,'Enter a search question.')
    try: evidence,mode = retrieve(db,body.question,body.limit)
    except Exception: raise HTTPException(503,'Retrieval service unavailable. Check the configured embedding/vector service.')
    return {'results':evidence,'retrieval_mode':mode}

@app.post('/query')
def query(body: Question,user: User | None = Depends(optional_user),db: Session = Depends(get_db)):
    if not body.question.strip(): raise HTTPException(422,'Enter a question.')
    start = time.perf_counter()
    try: evidence,mode = retrieve(db,body.question,body.limit)
    except Exception: raise HTTPException(503,'Retrieval service unavailable. Check the configured embedding/vector service.')
    result = answer(body.question.strip(),body.language,evidence,mode)
    result['elapsed_ms'] = round((time.perf_counter()-start)*1000)
    result['query_id'] = None
    if user:
        record = QueryRecord(id=str(uuid.uuid4()),user_id=user.id,question=body.question.strip(),response=json.dumps(result,ensure_ascii=False))
        db.add(record)
        db.commit()
        result['query_id'] = record.id
    return result

@app.get('/history')
def history(user: User = Depends(require_user),db: Session = Depends(get_db)):
    rows = db.scalars(select(QueryRecord).where(QueryRecord.user_id == user.id).order_by(QueryRecord.created_at.desc()).limit(50))
    return [{'id':r.id,'question':r.question,'response':json.loads(r.response),'created_at':r.created_at,'feedback':r.feedback} for r in rows]

@app.delete('/history',status_code=204)
def clear_history(user: User = Depends(require_user),db: Session = Depends(get_db)):
    db.execute(delete(QueryRecord).where(QueryRecord.user_id == user.id)); db.commit()

@app.post('/history/{query_id}/feedback')
def feedback(query_id: str,body: Feedback,user: User = Depends(require_user),db: Session = Depends(get_db)):
    row = db.scalar(select(QueryRecord).where(QueryRecord.id == query_id,QueryRecord.user_id == user.id))
    if not row: raise HTTPException(404,'Query not found.')
    row.feedback = body.value
    db.commit()
    return {'feedback':row.feedback}

# Only authenticated service calls reach this router. Legacy routes remain available
# in standalone mode for migration/testing, and are blocked in internal deployment.
from .internal import router as internal_router
app.include_router(internal_router)
