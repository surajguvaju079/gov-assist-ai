"""Offline contract, scope and migration tests for multilingual retrieval."""
import io
import json
import os
import unittest
from unittest.mock import patch
from urllib.error import HTTPError, URLError
from govassist.embeddings import gemini_embed, embedding_identity, backfill
from govassist.runtime import RuntimeUnavailable, validate_configuration, runtime_readiness


def vector(first=1.0, second=0.0):
    return [first, second] + [0.0] * 766


class Embeddings(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {'EMBEDDING_BACKEND': 'gemini', 'EMBEDDING_MODEL': 'gemini-embedding-001',
            'EMBEDDING_DIMENSIONS': '768', 'GEMINI_EMBEDDING_TIMEOUT': '20', 'SEMANTIC_MIN_SCORE': '0.45',
            'GEMINI_API_KEY': 'fake-test-key', 'GENERATION_BACKEND': 'extractive',
            'VECTOR_BACKEND': 'sql', 'OCR_BACKEND': 'disabled'})
        env.start()
        self.addCleanup(env.stop)

    def transport(self, payload):
        mock = patch('govassist.embeddings.build_opener')
        opener = mock.start()
        self.addCleanup(mock.stop)
        opener.return_value.open.return_value.__enter__.return_value.read.return_value = json.dumps(payload).encode()
        return opener.return_value.open

    def database(self, chunks=1):
        from sqlalchemy import create_engine
        from sqlalchemy.orm import sessionmaker
        from govassist.database import Base, User, Document, Chunk, DocumentPage, IndexReceipt
        engine = create_engine('sqlite:///:memory:')
        self.addCleanup(engine.dispose)
        Base.metadata.create_all(engine)
        factory = sessionmaker(engine, expire_on_commit=False)
        with factory() as db:
            db.add(User(id='operator', email='test@example.invalid', name='Test', role='ADMIN', password_hash='disabled'))
            db.add(Document(id='notice', title='Synthetic notice', source_url='https://example.gov.np/notice',
                department='Test', language='ne', sha256='a' * 64, status='ready',
                page_count=1, chunk_count=chunks, uploaded_by='operator'))
            db.add_all([Chunk(id=f'chunk-{index:03}', document_id='notice', page=1, position=index,
                             content=f'काल्पनिक परीक्षण फारामको दायाँ भागमा भेटको समय छ। {index}') for index in range(chunks)])
            db.add(DocumentPage(document_id='notice', page=1, content='Original OCR snapshot', needs_ocr=False))
            db.add(IndexReceipt(document_id='notice', version=7))
            db.commit()
        return factory

    def test_document_and_query_tasks_keep_key_out_of_url_and_normalize_vectors(self):
        request = self.transport({'embeddings': [{'values': vector(3, 4)}]})
        result = gemini_embed(['परीक्षण सूचना'], titles=['Synthetic title'])
        self.assertAlmostEqual(sum(x*x for x in result[0]), 1)
        req = request.call_args.args[0]
        self.assertEqual(req.full_url, 'https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-001:batchEmbedContents')
        self.assertNotIn('fake-test-key', req.full_url)
        self.assertEqual(req.get_header('X-goog-api-key'), 'fake-test-key')
        body = json.loads(req.data)['requests'][0]
        self.assertEqual(body['content']['parts'][0]['text'], 'परीक्षण सूचना')
        self.assertEqual(body['taskType'], 'RETRIEVAL_DOCUMENT')
        self.assertEqual(body['title'], 'Synthetic title')
        self.assertEqual(body['outputDimensionality'], 768)
        self.assertEqual(request.call_args.kwargs['timeout'], 20)
        gemini_embed(['Where is my booking schedule printed?'], task='query')
        query = json.loads(request.call_args.args[0].data)['requests'][0]
        self.assertEqual(query['taskType'], 'RETRIEVAL_QUERY')
        self.assertNotIn('title', query)

    def test_invalid_vectors_and_provider_errors_are_safe(self):
        for values in [[], [0.0]*768, [1.0], [True]*768, [float('nan')]*768]:
            with self.subTest(values_length=len(values)), patch('govassist.embeddings.build_opener') as opener:
                opener.return_value.open.return_value.__enter__.return_value.read.return_value = json.dumps({'embeddings': [{'values': values}]}).encode()
                with self.assertRaises(RuntimeUnavailable):
                    gemini_embed(['synthetic'])
        for error in [HTTPError('https://example.invalid', 403, 'fake-test-key', {}, io.BytesIO(b'private')),
                      URLError('fake-test-key'), TimeoutError('fake-test-key')]:
            with patch('govassist.embeddings.build_opener') as opener:
                opener.return_value.open.side_effect = error
                with self.assertRaises(RuntimeUnavailable) as caught:
                    gemini_embed(['synthetic'])
                self.assertNotIn('fake-test-key', str(caught.exception))
                self.assertNotIn('private', str(caught.exception))

    def test_configuration_identity_and_key_readiness(self):
        validate_configuration()
        self.assertIn(':768:', embedding_identity())
        with patch.dict(os.environ, {'EMBEDDING_DIMENSIONS':'1536'}):
            self.assertIn(':1536:', embedding_identity())
        for config in [{'EMBEDDING_DIMENSIONS':'13'}, {'GEMINI_EMBEDDING_TIMEOUT':'nan'},
                       {'GEMINI_EMBEDDING_TIMEOUT':'61'}, {'EMBEDDING_MODEL':'../private'},
                       {'EMBEDDING_MODEL':'gemini-embedding-2'}, {'SEMANTIC_MIN_SCORE':'nan'},
                       {'SEMANTIC_MIN_SCORE':'1.1'}]:
            with self.subTest(config=config), patch.dict(os.environ, config), self.assertRaises(ValueError):
                validate_configuration()
        with patch('govassist.runtime.installed_models') as ollama:
            self.assertTrue(runtime_readiness()['ready'])
            ollama.assert_not_called()
        with patch.dict(os.environ, {'GEMINI_API_KEY':''}):
            self.assertFalse(runtime_readiness()['checks']['embeddings']['ready'])
            with self.assertRaises(RuntimeUnavailable):
                gemini_embed(['synthetic'])

    def test_semantic_search_never_calls_dictionary_and_respects_document_scope(self):
        from sqlalchemy import select
        from govassist.database import Chunk, Document
        from govassist.pipeline import retrieve
        factory = self.database()
        with factory() as db:
            chunk = db.scalar(select(Chunk))
            chunk.embedding = json.dumps(vector())
            chunk.embedding_model = embedding_identity()
            db.add(Document(id='hidden', title='Hidden', source_url='', department='Test', language='en',
                sha256='b'*64, status='ready', page_count=1, chunk_count=1, uploaded_by='operator'))
            db.add(Chunk(id='hidden-chunk', document_id='hidden', page=1, position=0,
                content='Hidden source', embedding=json.dumps(vector()), embedding_model=embedding_identity()))
            db.commit()
            with patch('govassist.pipeline.embed', return_value=[vector()]) as embed, patch('govassist.pipeline.rank_spans') as dictionary:
                found, mode = retrieve(db, 'Where is my booking schedule printed?', document_ids=['notice'])
                self.assertEqual(mode, 'semantic')
                self.assertEqual([item['document_id'] for item in found], ['notice'])
                self.assertEqual(found[0]['page'], 1)
                self.assertEqual(found[0]['chunk_id'], 'chunk-000')
                self.assertIn('काल्पनिक', found[0]['excerpt'])
                self.assertEqual(embed.call_args.kwargs['task'], 'query')
                dictionary.assert_not_called()
                self.assertEqual(retrieve(db, 'anything', document_ids=[]), ([], 'semantic'))
            with patch('govassist.pipeline.embed', return_value=[vector(0,1)]):
                self.assertEqual(retrieve(db, 'unrelated', document_ids=['notice']), ([], 'semantic'))
            chunk.embedding_model = 'old-model'
            db.commit()
            with patch('govassist.pipeline.embed') as embed, self.assertRaises(RuntimeUnavailable):
                retrieve(db, 'question', document_ids=['notice'])
            embed.assert_not_called()

    def test_related_passages_without_requested_fact_allow_explicit_abstention(self):
        from govassist.pipeline import answer
        evidence = [{'chunk_id':'fixture', 'document_id':'notice', 'title':'Test', 'page':1,
                     'excerpt':'SYNTHETIC: appointments are printed on the form.', 'score':0.7,
                     'source_url':'https://example.gov.np/test', 'document_url':'/test'}]
        with patch.dict(os.environ, {'GENERATION_BACKEND':'gemini'}), patch('govassist.pipeline.gemini_generate', return_value='[INSUFFICIENT_EVIDENCE]'):
            result=answer('What is the booking fee?', 'en', evidence, 'semantic')
            self.assertEqual(result['mode'], 'no-evidence')
            self.assertEqual(result['sources'], [])
            self.assertEqual(result['retrieval_mode'], 'semantic')
            self.assertNotIn('INSUFFICIENT_EVIDENCE', result['answer'])

    def test_semantic_search_retains_distinct_sections_on_one_page(self):
        from sqlalchemy import select
        from govassist.database import Chunk
        from govassist.pipeline import retrieve
        factory = self.database(chunks=2)
        with factory() as db:
            for chunk in db.scalars(select(Chunk)):
                chunk.embedding=json.dumps(vector())
                chunk.embedding_model=embedding_identity()
            db.commit()
            with patch('govassist.pipeline.embed', return_value=[vector()]):
                results, mode=retrieve(db, 'Compare both sections')
            self.assertEqual(mode, 'semantic')
            self.assertEqual(len(results), 2)
            self.assertEqual({row['page'] for row in results}, {1})

    def test_optional_chroma_query_is_scoped_before_vector_search(self):
        from govassist.database import Chunk
        from govassist.pipeline import retrieve
        factory=self.database()
        with factory() as db:
            chunk=db.get(Chunk,'chunk-000')
            chunk.embedding=json.dumps(vector())
            chunk.embedding_model=embedding_identity()
            db.commit()
            with patch.dict(os.environ,{'VECTOR_BACKEND':'chroma'}), patch('govassist.pipeline.embed',return_value=[vector()]), patch('govassist.pipeline.chroma_collection') as collection:
                collection.return_value.query.return_value={'ids':[['chunk-000']],'distances':[[0.2]]}
                results,mode=retrieve(db,'Where is my booking schedule?',document_ids=['notice'])
                self.assertEqual(mode,'semantic')
                self.assertEqual(len(results),1)
                self.assertEqual(collection.return_value.query.call_args.kwargs['where'],
                                 {'document_id':{'$in':['notice']}})

    def test_backfill_is_idempotent_preserves_citations_ocr_and_receipts(self):
        from sqlalchemy import select
        from govassist.database import Chunk, DocumentPage, IndexReceipt
        factory = self.database(chunks=17)
        with patch('govassist.database.SessionLocal', factory), patch('govassist.pipeline.embed', side_effect=lambda texts, **kw: [vector() for _ in texts]) as embed:
            self.assertEqual(backfill(report=lambda _:None), 17)
            self.assertEqual([len(call.args[0]) for call in embed.call_args_list], [16,1])
            self.assertEqual(backfill(report=lambda _:None), 0)
            self.assertEqual(embed.call_count, 2)
        with factory() as db:
            chunks = list(db.scalars(select(Chunk)))
            self.assertTrue(all(chunk.embedding_model == embedding_identity() for chunk in chunks))
            self.assertEqual(db.get(DocumentPage, ('notice',1)).content, 'Original OCR snapshot')
            self.assertEqual(db.get(IndexReceipt, 'notice').version, 7)
            self.assertEqual(chunks[0].id, 'chunk-000')

    def test_backfill_network_failure_leaves_entire_document_unchanged(self):
        from sqlalchemy import select
        from govassist.database import Chunk, Document
        factory = self.database(chunks=17)
        with patch('govassist.database.SessionLocal', factory), patch('govassist.pipeline.embed', side_effect=[[vector()]*16, RuntimeUnavailable('offline')]):
            with self.assertRaises(RuntimeUnavailable):
                backfill(report=lambda _:None)
        with factory() as db:
            self.assertTrue(all(chunk.embedding is None for chunk in db.scalars(select(Chunk))))
            self.assertEqual(db.get(Document,'notice').status, 'ready')

    def test_backfill_detects_concurrent_source_changes(self):
        from govassist.database import Chunk
        factory = self.database()
        def changed_source(texts, **kwargs):
            with factory() as db:
                db.get(Chunk,'chunk-000').content='A concurrently reindexed source.'
                db.commit()
            return [vector()]
        with patch('govassist.database.SessionLocal', factory), patch('govassist.pipeline.embed', side_effect=changed_source):
            with self.assertRaisesRegex(RuntimeUnavailable, 'changed during'):
                backfill(report=lambda _:None)
        with factory() as db:
            chunk=db.get(Chunk,'chunk-000')
            self.assertIsNone(chunk.embedding)
            self.assertEqual(chunk.content,'A concurrently reindexed source.')

    def test_readiness_detects_new_or_incompatible_embedding_index(self):
        from fastapi import Response
        from govassist.main import readiness
        from govassist.database import Chunk
        factory=self.database()
        with factory() as db:
            response=Response()
            result=readiness(response,db)
            self.assertEqual(response.status_code,503)
            self.assertTrue(result['runtime_ready'])
            self.assertEqual(result['corpus']['reindex_required'],1)
            chunk=db.get(Chunk,'chunk-000')
            chunk.embedding=json.dumps(vector())
            chunk.embedding_model=embedding_identity()
            db.commit()
            self.assertTrue(readiness(Response(),db)['ready'])
            with patch.dict(os.environ,{'EMBEDDING_DIMENSIONS':'1536'}):
                self.assertEqual(readiness(Response(),db)['corpus']['reindex_required'],1)

    def test_new_upload_index_uses_document_embeddings(self):
        from sqlalchemy import select
        from govassist.database import Chunk, Document
        from govassist.pipeline import index_document
        factory = self.database()
        with factory() as db, patch('govassist.pipeline.extract_pdf', return_value=[(1,'SYNTHETIC: A new document with instructions for booking appointments.')]), patch('govassist.pipeline.gemini_embed', return_value=[vector()]) as embed:
            document = db.get(Document,'notice')
            index_document(db,document)
            self.assertEqual(document.status, 'ready')
            chunks = list(db.scalars(select(Chunk)))
            self.assertEqual(len(chunks), 1)
            self.assertEqual(chunks[0].embedding_model, embedding_identity())
            self.assertEqual(embed.call_args.kwargs['task'], 'document')


if __name__ == '__main__':
    unittest.main()
