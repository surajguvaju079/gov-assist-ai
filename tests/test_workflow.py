"""Integration tests use synthetic PDFs, never official government guidance."""
import io
import os
import tempfile
import unittest
import uuid
from unittest.mock import patch
sandbox = tempfile.TemporaryDirectory(prefix='govassist-test-')
os.environ.update(AI_INTERNAL_ONLY='false',AI_INTERNAL_SECRET='',DATA_DIR=sandbox.name,DATABASE_URL=f'sqlite:///{sandbox.name}/test.db',EMBEDDING_BACKEND='lexical',GENERATION_BACKEND='extractive',OCR_BACKEND='disabled')
from fastapi.testclient import TestClient
from pypdf import PdfWriter, PdfReader
from pypdf.generic import DictionaryObject, NameObject, DecodedStreamObject
from sqlalchemy import select
from govassist.main import app
from govassist.database import SessionLocal, User, DocumentPage
from govassist.pipeline import chunk_text, answer, tokens
from govassist.runtime import RuntimeUnavailable

def sample_pdf(topic='passport'):
    writer = PdfWriter()
    for text in ['SYNTHETIC TEST FIXTURE. Library opening hours are in a separate notice.', f'SYNTHETIC TEST FIXTURE. The {topic} enrollment process starts with online pre-enrollment. Keep the application PDF for your appointment.']:
        page=writer.add_blank_page(width=600,height=800)
        font=DictionaryObject({NameObject('/Type'):NameObject('/Font'),NameObject('/Subtype'):NameObject('/Type1'),NameObject('/BaseFont'):NameObject('/Helvetica')})
        page[NameObject('/Resources')]=DictionaryObject({NameObject('/Font'):DictionaryObject({NameObject('/F1'):writer._add_object(font)})})
        stream=DecodedStreamObject(); stream.set_data(f'BT /F1 12 Tf 40 700 Td ({text}) Tj ET'.encode()); page[NameObject('/Contents')]=writer._add_object(stream)
    output=io.BytesIO(); writer.write(output); return output.getvalue()

class Workflow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client=TestClient(app); cls.client.__enter__(); cls.admin=TestClient(app)
        result=cls.admin.post('/auth/register',json={'name':'Admin','email':'admin@example.com','password':'TestOnly-Password123!'})
        assert result.status_code==201,result.text
        with SessionLocal() as db:
            user=db.scalar(select(User).where(User.email=='admin@example.com')); user.role='ADMIN'; db.commit()
        cls.pdf=sample_pdf(); result=cls.upload(cls.pdf)
        assert result.status_code==202,result.text
        cls.id=result.json()['id']
    @classmethod
    def upload(cls,pdf,source='https://example.gov.np/test-fixture'):
        return cls.admin.post('/documents',data={'title':'Synthetic test fixture','department':'Testing','source_url':source,'language':'en'},files={'file':('test.pdf',pdf,'application/pdf')})
    @classmethod
    def tearDownClass(cls):
        cls.admin.close(); cls.client.__exit__(None,None,None); sandbox.cleanup()
    def citizen(self):
        client=TestClient(app)
        result=client.post('/auth/register',json={'name':'Citizen','email':f'{uuid.uuid4()}@example.com','password':'TestOnly-Password123!','role':'ADMIN'})
        self.assertEqual(result.status_code,201); self.assertEqual(result.json()['role'],'USER'); return client
    def test_auth_and_roles(self):
        self.assertEqual(self.client.post('/documents',data={}).status_code,401)
        c=self.citizen(); self.assertEqual(c.post('/documents',data={}).status_code,403)
        self.assertEqual(c.delete(f'/documents/{self.id}').status_code,403)
        self.assertEqual(c.post('/auth/logout').status_code,204); self.assertEqual(c.get('/auth/me').status_code,401)
        self.assertEqual(c.post('/auth/login',json={'email':'admin@example.com','password':'wrong'}).status_code,401)
        self.assertEqual(c.post('/auth/login',json={'email':'admin@example.com','password':'TestOnly-Password123!'}).status_code,200); c.close()
    def test_admin_login_is_required_for_management(self):
        visitor=TestClient(app)
        self.assertEqual(visitor.post('/auth/admin/login',json={'email':'admin@example.com','password':'wrong'}).status_code,401)
        self.assertEqual(visitor.get('/auth/me').status_code,401)
        citizen=self.citizen()
        email=citizen.get('/auth/me').json()['email']
        citizen.post('/auth/logout')
        self.assertEqual(citizen.post('/auth/admin/login',json={'email':email,'password':'TestOnly-Password123!'}).status_code,403)
        self.assertEqual(citizen.get('/auth/me').status_code,401)
        response=visitor.post('/auth/admin/login',json={'email':'admin@example.com','password':'TestOnly-Password123!'})
        self.assertEqual(response.status_code,200);self.assertEqual(response.json()['role'],'ADMIN')
        self.assertEqual(visitor.get('/auth/me').json()['role'],'ADMIN')
        self.assertEqual(self.client.post('/query',json={'question':'passport'}).status_code,200)
        visitor.close();citizen.close()

    def test_page_evidence_and_languages(self):
        doc=next(d for d in self.client.get('/documents').json() if d['id']==self.id)
        self.assertEqual(doc['status'],'ready'); self.assertEqual(doc['page_count'],2)
        for question,language in [('passport enrollment','en'),('राहदानी','ne')]:
            response=self.client.post('/query',json={'question':question,'language':language}); self.assertEqual(response.status_code,200)
            data=response.json(); self.assertEqual(data['mode'],'extractive'); self.assertEqual(data['retrieval_mode'],'lexical')
            self.assertEqual(len(data['sources']),1); self.assertEqual(data['sources'][0]['page'],2); self.assertIn('#page=2',data['sources'][0]['document_url'])
        self.assertEqual(self.client.get(f'/documents/{self.id}/file').headers['content-type'],'application/pdf')
        data=self.client.post('/query',json={'question':'astronomy Jupiter moons'}).json()
        self.assertEqual(data['mode'],'no-evidence'); self.assertEqual(data['sources'],[])
    def test_history_ownership_and_feedback(self):
        a,b=self.citizen(),self.citizen(); result=a.post('/query',json={'question':'passport'}).json()
        self.assertEqual(len(a.get('/history').json()),1); self.assertEqual(b.get('/history').json(),[])
        path=f'/history/{result["query_id"]}/feedback'
        self.assertEqual(b.post(path,json={'value':'helpful'}).status_code,404)
        self.assertEqual(a.post(path,json={'value':'helpful'}).status_code,200)
        self.assertEqual(a.get('/history').json()[0]['feedback'],'helpful')
        self.assertEqual(a.delete('/history').status_code,204); self.assertEqual(a.get('/history').json(),[]); a.close(); b.close()
    def test_upload_validation_and_ocr_state(self):
        self.assertEqual(self.upload(self.pdf).status_code,409)
        self.assertEqual(self.upload(self.pdf,'https://evil.example/test').status_code,422)
        self.assertEqual(self.upload(b'not pdf').status_code,422)
        self.assertEqual(self.upload(b'%PDF-'+b'x'*(10*1024*1024)).status_code,413)
        writer=PdfWriter(); writer.add_blank_page(width=400,height=500); output=io.BytesIO(); writer.write(output)
        result=self.upload(output.getvalue()); self.assertEqual(result.status_code,202); id=result.json()['id']
        doc=next(d for d in self.admin.get('/documents').json() if d['id']==id)
        self.assertEqual(doc['status'],'needs_ocr'); self.assertEqual(doc['chunk_count'],0)
        self.assertEqual(self.client.get(f'/documents/{id}').status_code,404)
        self.assertEqual(self.client.get(f'/documents/{id}/pages/1').status_code,404)
        page=self.admin.get(f'/documents/{id}/pages/1').json()
        self.assertEqual(page['state'],'needs_ocr'); self.assertEqual(page['passages'],[])
        self.assertEqual(self.admin.get(f'/documents/{id}').json()['pages'][0]['state'],'needs_ocr')
        self.assertFalse(any(d['id']==id for d in self.client.get('/documents').json()))
        self.assertEqual(self.client.get(f'/documents/{id}/file').status_code,404)
        self.assertEqual(self.admin.delete(f'/documents/{id}').status_code,204)
        self.assertEqual(self.admin.post(f'/documents/{self.id}/reindex').status_code,202)
    def test_validation_and_origin(self):
        for data in [{'question':' '},{'question':'x'*1001},{'question':'passport','language':'fr'}]:
            self.assertEqual(self.client.post('/query',json=data).status_code,422)
        self.assertEqual(self.client.post('/auth/login',headers={'Origin':'https://evil.example'},json={'email':'x@y.com','password':'test'}).status_code,403)
    def test_citation_guard_and_chunking(self):
        pieces=chunk_text(' '.join(['document']*400)); self.assertGreater(len(pieces),1); self.assertTrue(all(len(p)<=900 for p in pieces))
        evidence=self.client.post('/search',json={'question':'passport'}).json()['results']
        with patch.dict(os.environ,{'GENERATION_BACKEND':'ollama'}):
            with patch('govassist.pipeline.ollama',return_value={'message':{'content':'Unsupported [99]'}}): self.assertEqual(answer('passport','en',evidence,'semantic')['mode'],'extractive')
            with patch('govassist.pipeline.ollama',return_value={'message':{'content':'Keep the application PDF [1].'}}): self.assertEqual(answer('passport','en',evidence,'semantic')['mode'],'rag')
        self.assertIn('राहदानी',tokens('passport'))
    def test_partial_document_exposes_ocr_page_without_invented_text(self):
        reader=PdfReader(io.BytesIO(self.pdf)); writer=PdfWriter()
        writer.add_page(reader.pages[1]); writer.add_blank_page(width=400,height=500)
        output=io.BytesIO(); writer.write(output)
        result=self.upload(output.getvalue()); self.assertEqual(result.status_code,202)
        id=result.json()['id']
        try:
            detail=self.client.get(f'/documents/{id}').json()
            self.assertEqual(detail['status'],'partial_ocr')
            self.assertEqual([p['state'] for p in detail['pages']],['indexed','needs_ocr'])
            page=self.client.get(f'/documents/{id}/pages/2').json()
            self.assertEqual(page['text'],''); self.assertEqual(page['passages'],[])
            self.assertEqual(page['state'],'needs_ocr')
        finally: self.admin.delete(f'/documents/{id}')

    def test_document_page_review_matches_indexed_citation(self):
        import hashlib
        detail=self.client.get(f'/documents/{self.id}')
        self.assertEqual(detail.status_code,200)
        self.assertEqual(detail.json()['sha256'],hashlib.sha256(self.pdf).hexdigest())
        self.assertTrue(detail.json()['snapshot_available'])
        self.assertEqual([p['page'] for p in detail.json()['pages']],[1,2])
        evidence=self.client.post('/search',json={'question':'passport'}).json()['results'][0]
        page=self.client.get(f'/documents/{self.id}/pages/2').json()
        self.assertEqual(page['state'],'indexed')
        self.assertIn('passport',page['text'])
        self.assertIn(evidence['chunk_id'],[p['id'] for p in page['passages']])
        for number in [0,-1,3]: self.assertEqual(self.client.get(f'/documents/{self.id}/pages/{number}').status_code,404)
        self.assertEqual(self.client.get('/documents/missing/pages/1').status_code,404)

    def test_legacy_page_review_and_reindex_snapshot(self):
        with SessionLocal() as db:
            from sqlalchemy import delete
            db.execute(delete(DocumentPage).where(DocumentPage.document_id==self.id)); db.commit()
        try:
            self.assertFalse(self.client.get(f'/documents/{self.id}').json()['snapshot_available'])
            page=self.client.get(f'/documents/{self.id}/pages/2').json()
            self.assertEqual(page['state'],'not_recorded'); self.assertIsNone(page['text'])
            self.assertTrue(page['passages'])
        finally: self.admin.post(f'/documents/{self.id}/reindex')
        self.assertTrue(self.client.get(f'/documents/{self.id}').json()['snapshot_available'])
        with SessionLocal() as db:
            self.assertEqual(len(list(db.scalars(select(DocumentPage).where(DocumentPage.document_id==self.id)))),2)

    def test_failed_reindex_keeps_previous_snapshot_for_admin(self):
        before=self.admin.get(f'/documents/{self.id}/pages/2').json()
        with patch('govassist.pipeline.extract_pdf',side_effect=ValueError('invalid PDF')):
            self.admin.post(f'/documents/{self.id}/reindex')
        try:
            self.assertEqual(self.client.get(f'/documents/{self.id}').status_code,404)
            self.assertEqual(self.client.get(f'/documents/{self.id}/pages/2').status_code,404)
            self.assertEqual(self.admin.get(f'/documents/{self.id}/pages/2').json(),before)
        finally: self.admin.post(f'/documents/{self.id}/reindex')

    def test_readiness_detects_missing_embeddings(self):
        self.assertEqual(self.client.get('/readiness').status_code, 200)
        with patch.dict(os.environ, {'EMBEDDING_BACKEND':'ollama'}):
            with patch('govassist.runtime.installed_models', return_value={'bge-m3:latest'}):
                response=self.client.get('/readiness')
                self.assertEqual(response.status_code,503)
                self.assertTrue(response.json()['runtime_ready'])
                self.assertGreater(response.json()['corpus']['reindex_required'],0)
            with patch('govassist.runtime.installed_models', side_effect=RuntimeUnavailable('offline')):
                self.assertFalse(self.client.get('/readiness').json()['runtime_ready'])
    def test_embedding_validation_and_unload(self):
        from govassist.pipeline import embed, ollama
        for vectors in [[[0.0,0.0]], [[True,1.0]], [[float('nan'),1]], [[1.0],[1.0,2.0]]]:
            with patch('govassist.pipeline.ollama',return_value={'embeddings':vectors}):
                with self.assertRaises(ValueError): embed(['one','two'] if len(vectors)==2 else ['one'])
        with patch('govassist.pipeline.request_json',return_value={}) as request:
            ollama('/api/embed',{'input':['hello']})
            self.assertEqual(request.call_args[0][1]['keep_alive'],'0')
    def test_semantic_adapter_and_service_failure(self):
        import json
        from govassist.database import Chunk
        from govassist.pipeline import retrieve, EMBEDDING_MODEL
        with SessionLocal() as db:
            chunks=list(db.scalars(select(Chunk)))
            for chunk in chunks:
                chunk.embedding=json.dumps([1.0,0.0]); chunk.embedding_model=EMBEDDING_MODEL
            db.commit()
            with patch.dict(os.environ,{'EMBEDDING_BACKEND':'ollama'}):
                with patch('govassist.pipeline.embed',return_value=[[1.0,0.0]]):
                    found,mode=retrieve(db,'passport'); self.assertEqual(mode,'semantic'); self.assertTrue(found)
                with patch('govassist.pipeline.embed',side_effect=OSError('model offline')):
                    self.assertEqual(self.client.post('/search',json={'question':'passport'}).status_code,503)
            for chunk in chunks: chunk.embedding=None; chunk.embedding_model=None
            db.commit()
    def test_ocr_cpu_configuration_avoids_onednn_regression(self):
        import sys
        from types import SimpleNamespace
        from unittest.mock import MagicMock
        from govassist.pipeline import ocr_engine
        constructor=MagicMock()
        ocr_engine.cache_clear()
        try:
            with patch.dict(sys.modules,{'paddleocr':SimpleNamespace(PaddleOCR=constructor)}), patch.dict(os.environ,{'OCR_ENABLE_MKLDNN':'false','OCR_DEVICE':'cpu','OCR_MODEL_VERSION':'PP-OCRv5','OCR_CPU_THREADS':'2'}):
                ocr_engine()
                self.assertFalse(constructor.call_args.kwargs['enable_mkldnn'])
                self.assertEqual(constructor.call_args.kwargs['device'],'cpu')
                self.assertEqual(constructor.call_args.kwargs['ocr_version'],'PP-OCRv5')
                self.assertEqual(constructor.call_args.kwargs['cpu_threads'],2)
                self.assertEqual(constructor.call_args.kwargs['text_det_limit_side_len'],960)
                self.assertEqual(constructor.call_args.kwargs['text_det_limit_type'],'max')
                self.assertEqual(constructor.call_args.kwargs['text_recognition_batch_size'],1)
        finally: ocr_engine.cache_clear()

    def test_ocr_failure_detail_is_actionable_and_redacted(self):
        writer=PdfWriter();writer.add_blank_page(width=401,height=501)
        output=io.BytesIO();writer.write(output)
        with patch.dict(os.environ,{'OCR_BACKEND':'paddle'}), patch('govassist.pipeline.ocr_engine') as engine:
            engine.return_value.predict.side_effect=NotImplementedError('onednn ConvertPirAttribute2RuntimeAttribute private-provider-detail')
            with self.assertLogs('govassist.pipeline',level='ERROR'):
                response=self.upload(output.getvalue())
        id=response.json()['id']
        try:
            doc=self.admin.get(f'/documents/{id}').json()
            self.assertEqual(doc['status'],'failed')
            self.assertIn('OCR_ENABLE_MKLDNN=false',doc['detail'])
            self.assertNotIn('private-provider-detail',doc['detail'])
        finally: self.admin.delete(f'/documents/{id}')

    def test_ocr_adapter_preserves_page_position(self):
        from pathlib import Path
        from govassist.pipeline import extract_pdf
        writer=PdfWriter(); writer.add_blank_page(width=400,height=500)
        path=Path(sandbox.name)/'ocr-fixture.pdf'
        with path.open('wb') as target: writer.write(target)
        result=type('Result',(),{'json':{'res':{'page_index':0,'rec_texts':['Synthetic OCR fixture with enough readable characters.']}}})()
        with patch.dict(os.environ,{'OCR_BACKEND':'paddle'}):
            with patch('govassist.pipeline.ocr_engine') as engine:
                engine.return_value.predict.return_value=[result]
                pages=extract_pdf(path)
                self.assertEqual(pages[0][0],1); self.assertIn('Synthetic OCR',pages[0][1])
    def test_document_delete_clears_evidence(self):
        result=self.upload(sample_pdf('agriculture')); self.assertEqual(result.status_code,202); id=result.json()['id']
        self.assertTrue(any(r['document_id']==id for r in self.client.post('/search',json={'question':'agriculture'}).json()['results']))
        self.assertEqual(self.admin.delete(f'/documents/{id}').status_code,204)
        self.assertFalse(any(r['document_id']==id for r in self.client.post('/search',json={'question':'agriculture'}).json()['results']))
        self.assertEqual(self.client.get(f'/documents/{id}/file').status_code,404)
        self.assertEqual(self.client.get(f'/documents/{id}/pages/2').status_code,404)
        with SessionLocal() as db: self.assertIsNone(db.get(DocumentPage,(id,2)))
    def test_internal_api_requires_service_key_and_blocks_legacy_routes(self):
        secret = 'test-internal-key-' + 'x' * 32
        with patch.dict(os.environ, {'AI_INTERNAL_SECRET':secret, 'AI_INTERNAL_ONLY':'true'}):
            self.assertEqual(self.client.get('/internal/health').status_code,401)
            self.assertEqual(self.client.get('/internal/health',headers={'X-Service-Key':'incorrect'}).status_code,401)
            self.assertEqual(self.client.get('/internal/health',headers={'X-Service-Key':secret}).status_code,200)
            self.assertEqual(self.admin.post('/auth/admin/login',json={'email':'admin@example.com','password':'TestOnly-Password123!'}).status_code,404)
            self.assertEqual(self.admin.get('/documents').status_code,404)

    def test_internal_index_is_idempotent_and_retrieval_is_scoped(self):
        import hashlib
        secret = 'test-internal-key-' + 'x' * 32
        headers = {'X-Service-Key':secret}
        document_id = str(uuid.uuid4())
        pdf = sample_pdf('internalfixture')
        body = {'version':1,'title':'Internal fixture','source_url':'https://example.gov.np/test','department':'Testing','language':'en',
                'sha256':hashlib.sha256(pdf).hexdigest(),'download_url':'https://storage.invalid/fixture.pdf'}
        with patch.dict(os.environ, {'AI_INTERNAL_SECRET':secret,'AI_INTERNAL_ONLY':'true'}), patch('govassist.internal.download_pdf',return_value=pdf) as download:
            first = self.client.post(f'/internal/documents/{document_id}/index',json=body,headers=headers)
            self.assertEqual(first.status_code,200,first.text)
            self.assertEqual(first.json()['status'],'ready')
            again = self.client.post(f'/internal/documents/{document_id}/index',json=body,headers=headers)
            self.assertEqual(again.json()['chunk_count'],first.json()['chunk_count'])
            self.assertEqual(download.call_count,1)
            result = self.client.post('/internal/query',json={'question':'internalfixture','document_ids':[]},headers=headers)
            self.assertEqual(result.json()['sources'],[])
            result = self.client.post('/internal/query',json={'question':'internalfixture','document_ids':[document_id]},headers=headers)
            self.assertEqual(result.json()['sources'][0]['document_id'],document_id)
            self.assertEqual(self.client.get(f'/internal/documents/{document_id}/pages/2',headers=headers).status_code,200)
            self.assertEqual(self.client.post(f'/internal/documents/{document_id}/index',json={**body,'version':2},headers=headers).status_code,200)
            self.assertEqual(self.client.post(f'/internal/documents/{document_id}/index',json=body,headers=headers).status_code,409)
            self.assertEqual(self.client.delete(f'/internal/documents/{document_id}',headers=headers).status_code,204)
            self.assertEqual(self.client.delete(f'/internal/documents/{document_id}',headers=headers).status_code,204)

    def test_migration_can_reuse_existing_compatible_snapshot_without_ocr(self):
        import hashlib
        pdf = sample_pdf('migrationreuse')
        document_id = self.upload(pdf).json()['id']
        secret = 'test-internal-key-' + 'x' * 32
        body = {'version':1,'title':'Migrated fixture','source_url':'https://example.gov.np/test','department':'Testing','language':'en',
                'sha256':hashlib.sha256(pdf).hexdigest(),'download_url':'https://storage.invalid/fixture.pdf','reuse_existing':True}
        with patch.dict(os.environ, {'AI_INTERNAL_SECRET':secret}), patch('govassist.internal.download_pdf') as download:
            response = self.client.post(f'/internal/documents/{document_id}/index',json=body,headers={'X-Service-Key':secret})
            self.assertEqual(response.status_code,200,response.text)
            self.assertEqual(response.json()['status'],'ready')
            self.assertEqual(response.json()['title'],'Migrated fixture')
            download.assert_not_called()
            self.assertEqual(self.client.delete(f'/internal/documents/{document_id}',headers={'X-Service-Key':secret}).status_code,204)

    def test_internal_storage_download_rejects_unapproved_origins_and_checksum(self):
        from govassist.internal import download_pdf
        from fastapi import HTTPException
        with self.assertRaises(HTTPException): download_pdf('http://169.254.169.254/latest/meta-data/')
        with self.assertRaises(HTTPException): download_pdf('http://127.0.0.1:5000/api/auth/me')
        secret='test-internal-key-'+'x'*32
        body={'version':1,'title':'Fixture','source_url':'https://example.gov.np/test','department':'Testing','language':'en','sha256':'0'*64,'download_url':'https://storage.invalid/test.pdf'}
        with patch.dict(os.environ, {'AI_INTERNAL_SECRET':secret}), patch('govassist.internal.download_pdf',return_value=sample_pdf('badchecksum')):
            response=self.client.post(f'/internal/documents/{uuid.uuid4()}/index',json=body,headers={'X-Service-Key':secret})
            self.assertEqual(response.status_code,422)

    def test_question_specific_nepali_sections_and_same_page_citations(self):
        from test_relevance import NOTICE, NEPALI, INDIAN
        from govassist.database import Chunk
        from govassist.pipeline import retrieve
        with patch('govassist.pipeline.extract_pdf', return_value=[(1, NOTICE)]):
            response = self.upload(sample_pdf('question-specific-fixture'))
        self.assertEqual(response.status_code, 202)
        document_id = response.json()['id']
        try:
            for question, expected, excluded in [(NEPALI, 'अल्फा', 'बिटा'), (INDIAN, 'बिटा', 'अल्फा')]:
                result = self.client.post('/query', json={'question': question, 'language': 'ne'}).json()
                self.assertEqual(result['mode'], 'extractive')
                self.assertIn(expected, result['answer'])
                self.assertNotIn(excluded, result['answer'])
                self.assertEqual(len(result['sources']), 1)
                citation = result['sources'][0]
                self.assertEqual(citation['document_id'], document_id)
                page = self.client.get(f'/documents/{document_id}/pages/1').json()
                self.assertIn(citation['excerpt'], page['text'])
                self.assertIn(citation['chunk_id'], [p['id'] for p in page['passages']])
            with SessionLocal() as db:
                found, mode = retrieve(db, 'नेपाली र भारतीय नागरिकका कागजातहरू के के हुन्?', document_ids=[document_id])
                self.assertEqual(mode, 'lexical')
                self.assertEqual(len(found), 2)
                self.assertEqual(found[0]['page'], found[1]['page'])
                self.assertEqual(found[0]['chunk_id'], found[1]['chunk_id'])
                self.assertEqual(retrieve(db, NEPALI, document_ids=[])[0], [])
                self.assertEqual(len(list(db.scalars(select(Chunk).where(Chunk.document_id == document_id)))), 1)
            for question in ['मंगल ग्रहको तापक्रम कति छ?', 'नेपाली नागरिकका लागि शुल्क कति हो?']:
                result = self.client.post('/query', json={'question': question, 'language': 'ne'}).json()
                self.assertEqual(result['mode'], 'no-evidence')
                self.assertEqual(result['sources'], [])
        finally:
            self.admin.delete(f'/documents/{document_id}')

    def test_gemini_api_contract_and_no_evidence_guard(self):
        with patch.dict(os.environ, {'GENERATION_BACKEND':'gemini','GEMINI_API_KEY':'fake-unit-key','GEMINI_MODEL':'gemini-3.8-flash'}):
            with patch('govassist.pipeline.gemini_generate',return_value='The synthetic process starts with pre-enrollment [1].') as model:
                result=self.client.post('/query',json={'question':'passport enrollment','language':'en'})
                self.assertEqual(result.status_code,200)
                self.assertEqual(result.json()['mode'],'rag')
                self.assertEqual(result.json()['generation_backend'],'gemini')
                self.assertEqual(result.json()['sources'][0]['page'],2)
                self.assertNotIn('fake-unit-key',result.text)
                self.assertIn('passport',model.call_args.args[1])
                model.reset_mock()
                result=self.client.post('/query',json={'question':'astronomy Jupiter moons','language':'en'})
                self.assertEqual(result.json()['mode'],'no-evidence')
                model.assert_not_called()
            with patch('govassist.pipeline.gemini_generate',return_value='Incorrect citation [99].'):
                result=self.client.post('/query',json={'question':'passport enrollment','language':'en'})
                self.assertEqual(result.json()['mode'],'extractive')
                self.assertTrue(result.json()['sources'])
            with patch.dict(os.environ,{'GEMINI_API_KEY':''}):
                status=self.client.get('/readiness')
                self.assertEqual(status.status_code,503)
                self.assertFalse(status.json()['checks']['generation']['ready'])

if __name__=='__main__': unittest.main()
