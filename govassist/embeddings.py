"""Multilingual Gemini text embeddings and explicit, resumable index maintenance."""
import argparse
import json
import math
import os
import re
from urllib.error import HTTPError, URLError
from urllib.request import Request, build_opener
from .gemini import NoRedirects
from .runtime import RuntimeUnavailable

MAX_RESPONSE_BYTES = 2 * 1024 * 1024


def embedding_model():
    default = 'gemini-embedding-001' if os.getenv('EMBEDDING_BACKEND') == 'gemini' else 'bge-m3'
    model = os.getenv('EMBEDDING_MODEL', default).strip()
    if os.getenv('EMBEDDING_BACKEND') == 'gemini':
        model = model.removeprefix('models/')
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]{0,127}', model):
            raise ValueError('EMBEDDING_MODEL must be a Gemini model ID, not a URL or path.')
        # Embedding 2 uses different task-prefix semantics; it is not interchangeable.
        if model != 'gemini-embedding-001':
            raise ValueError('The Gemini text embedding adapter supports gemini-embedding-001.')
    return model


def embedding_identity():
    model = embedding_model()
    if os.getenv('EMBEDDING_BACKEND') == 'gemini':
        return f'gemini:{model}:{int(os.getenv("EMBEDDING_DIMENSIONS", "768"))}:retrieval-v1'
    return model  # Preserve compatibility with existing Ollama indexes.


def validated_vectors(vectors, count, dimensions=None):
    if (not isinstance(vectors, list) or len(vectors) != count
            or not all(isinstance(vector, list) and vector
                       and all(isinstance(value, (int, float)) and not isinstance(value, bool)
                               and math.isfinite(value) for value in vector)
                       and 0 < math.hypot(*vector) < math.inf for vector in vectors)
            or len({len(vector) for vector in vectors}) != 1
            or (dimensions is not None and any(len(vector) != dimensions for vector in vectors))):
        raise ValueError('Embedding service returned invalid vectors.')
    return vectors


def gemini_embed(texts, task='document', titles=None):
    if not texts:
        return []
    if task not in ('document', 'query') or len(texts) > 16:
        raise ValueError('Use document/query embedding tasks and batches of at most 16 texts.')
    if any(not isinstance(text, str) or not text.strip() or len(text) > 12000 for text in texts):
        raise ValueError('Embedding text must be nonempty and at most 12000 characters.')
    if titles is not None and len(titles) != len(texts):
        raise ValueError('Embedding titles must align with the input texts.')
    key = os.getenv('GEMINI_API_KEY', '').strip()
    if not key:
        raise RuntimeUnavailable('Gemini embeddings require GEMINI_API_KEY in the AI service.')
    model = 'models/' + embedding_model()
    dimensions = int(os.getenv('EMBEDDING_DIMENSIONS', '768'))
    requests = []
    for index, text in enumerate(texts):
        item = {'model': model, 'content': {'parts': [{'text': text}]},
                'taskType': 'RETRIEVAL_DOCUMENT' if task == 'document' else 'RETRIEVAL_QUERY',
                'outputDimensionality': dimensions}
        if task == 'document' and titles is not None:
            item['title'] = titles[index]
        requests.append(item)
    request = Request(f'https://generativelanguage.googleapis.com/v1beta/{model}:batchEmbedContents',
                      data=json.dumps({'requests': requests}, ensure_ascii=False).encode(), method='POST',
                      headers={'Content-Type': 'application/json', 'x-goog-api-key': key})
    try:
        with build_opener(NoRedirects()).open(request, timeout=float(os.getenv('GEMINI_EMBEDDING_TIMEOUT', '20'))) as response:
            raw = response.read(MAX_RESPONSE_BYTES + 1)
        if len(raw) > MAX_RESPONSE_BYTES:
            raise ValueError('Oversized response.')
        result = json.loads(raw)
        vectors = [item['values'] for item in result['embeddings']]
        validated_vectors(vectors, len(texts), dimensions)
        # Truncated Gemini 001 vectors require normalization; store unit vectors.
        normalized = []
        for vector in vectors:
            norm = math.hypot(*vector)
            normalized.append([value / norm for value in vector])
        return normalized
    except HTTPError as error:
        status = error.code
        error.close()
        detail = {400: 'Check the embedding model and request settings.',
                  401: 'Check the Gemini API key.', 403: 'The project cannot access Gemini embeddings.',
                  404: 'The embedding model is unavailable.', 429: 'Embedding quota or rate limit exceeded.'}.get(status, 'The embedding service is temporarily unavailable.')
        raise RuntimeUnavailable(f'Gemini embeddings failed (HTTP {status}). {detail}') from None
    except (TimeoutError, URLError, OSError):
        raise RuntimeUnavailable('Gemini embeddings connection failed or timed out. Check AI server connectivity.') from None
    except (ValueError, TypeError, KeyError, AttributeError):
        raise RuntimeUnavailable('Gemini embeddings returned invalid vectors or response data.') from None


def backfill(report=print):
    """Embed existing chunks without changing OCR, citations, status or receipts.

    Network calls run outside transactions. Each document is updated atomically,
    and concurrent deletion/reindex is detected before any vectors are written.
    """
    from sqlalchemy import select
    from .database import SessionLocal, Document, Chunk
    from .pipeline import embed, chroma_collection
    identity = embedding_identity()
    with SessionLocal() as db:
        ids = list(db.scalars(select(Document.id).where(Document.status.in_(['ready', 'partial_ocr']))))
    completed = 0
    for document_id in ids:
        with SessionLocal() as db:
            document = db.get(Document, document_id)
            if not document or document.status not in ('ready', 'partial_ocr'):
                continue
            title = document.title
            chunks = list(db.scalars(select(Chunk).where(Chunk.document_id == document_id).order_by(Chunk.id)))
            snapshot = [(chunk.id, chunk.page, chunk.content, chunk.embedding, chunk.embedding_model) for chunk in chunks]
        pending = [row for row in snapshot if not row[3] or row[4] != identity]
        vectors = {}
        for start in range(0, len(pending), 16):
            batch = pending[start:start + 16]
            values = embed([row[2] for row in batch], task='document', titles=[title] * len(batch))
            vectors.update(zip([row[0] for row in batch], values))
        with SessionLocal() as db:
            document = db.get(Document, document_id)
            chunks = list(db.scalars(select(Chunk).where(Chunk.document_id == document_id).order_by(Chunk.id)))
            current = [(chunk.id, chunk.page, chunk.content, chunk.embedding, chunk.embedding_model) for chunk in chunks]
            if not document or document.status not in ('ready', 'partial_ocr') or document.title != title or current != snapshot:
                raise RuntimeUnavailable('Document changed during embedding backfill. Retry the command.')
            for chunk in chunks:
                if chunk.id in vectors:
                    chunk.embedding = json.dumps(vectors[chunk.id])
                    chunk.embedding_model = identity
            if os.getenv('VECTOR_BACKEND', 'sql') == 'chroma' and chunks:
                chroma_collection().upsert(ids=[chunk.id for chunk in chunks],
                    embeddings=[json.loads(chunk.embedding) for chunk in chunks],
                    documents=[chunk.content for chunk in chunks],
                    metadatas=[{'document_id': document_id, 'page': chunk.page} for chunk in chunks])
            db.commit()
        completed += len(vectors)
        report(json.dumps({'document_id': document_id, 'embedded_chunks': len(vectors), 'embedding_identity': identity}))
    return completed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['probe', 'backfill'])
    args = parser.parse_args()
    try:
        from .runtime import validate_configuration
        validate_configuration()
        if os.getenv('EMBEDDING_BACKEND', 'lexical') == 'lexical':
            raise RuntimeUnavailable('Select EMBEDDING_BACKEND=gemini or ollama before embedding.')
        if args.action == 'backfill':
            count = backfill()
            print(json.dumps({'embedding_backfill': 'complete', 'updated_chunks': count}))
        else:
            from .pipeline import embed, cosine
            documents = embed(['परीक्षण सूचना: भेटको मिति र समय फारामको तल्लो दायाँ भागमा लेखिएको छ।',
                               'परीक्षण: बृहस्पति ग्रहको वायुमण्डल हाइड्रोजन र हिलियमले बनेको छ।'], task='document')
            query = embed(['Where is my appointment date and time printed?'], task='query')[0]
            scores = [cosine(query, vector) for vector in documents]
            if scores[0] <= scores[1]:
                raise RuntimeUnavailable('Cross-language ranking probe failed.')
            print(json.dumps({'embedding_probe': 'passed', 'model': embedding_identity(),
                              'dimensions': len(query), 'scores': scores,
                              'note': 'Synthetic English/Nepali ranking check, not a corpus quality evaluation.'}))
    except (RuntimeUnavailable, ValueError) as error:
        parser.exit(1, str(error) + '\n')


if __name__ == '__main__':
    main()
