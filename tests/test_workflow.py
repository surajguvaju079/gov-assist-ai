"""Integration tests use synthetic PDFs, never official government guidance."""
import io
import os
import tempfile
import unittest
import uuid
from unittest.mock import patch
sandbox = tempfile.TemporaryDirectory(prefix='govassist-test-')
os.environ.update(DATA_DIR=sandbox.name,DATABASE_URL=f'sqlite:///{sandbox.name}/test.db',EMBEDDING_BACKEND='lexical',GENERATION_BACKEND='extractive',OCR_BACKEND='disabled')
from fastapi.testclient import TestClient
from pypdf import PdfWriter
from pypdf.generic import DictionaryObject, NameObject, DecodedStreamObject
from sqlalchemy import select
from govassist.main import app
from govassist.database import SessionLocal, User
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
if __name__=='__main__': unittest.main()
