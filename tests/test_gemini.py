"""Offline Gemini adapter tests. No real credentials, documents or API calls."""
import io
import json
import os
import socket
import ssl
import unittest
from unittest.mock import patch
from urllib.error import HTTPError, URLError
from govassist.gemini import generate, MAX_RESPONSE_BYTES, NoRedirects
from govassist.runtime import RuntimeUnavailable, runtime_readiness, validate_configuration


def completion(text='The synthetic code is 42 [1].', finish='STOP'):
    return {'candidates':[{'finishReason':finish,'content':{'parts':[{'text':text}]}}]}

class Gemini(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {'GENERATION_BACKEND':'gemini','GEMINI_API_KEY':'test-only-not-a-real-key',
            'GEMINI_MODEL':'gemini-3.8-flash','GEMINI_REQUEST_TIMEOUT':'45','GEMINI_MAX_OUTPUT_TOKENS':'2048',
            'EMBEDDING_BACKEND':'lexical','VECTOR_BACKEND':'sql','OCR_BACKEND':'disabled'})
        env.start()
        self.addCleanup(env.stop)

    def transport(self, payload):
        mock = patch('govassist.gemini.build_opener')
        opener = mock.start()
        self.addCleanup(mock.stop)
        opener.return_value.open.return_value.__enter__.return_value.read.return_value = json.dumps(payload).encode()
        return opener.return_value.open

    def test_rest_payload_keeps_credentials_in_headers_and_sends_only_prompt_text(self):
        request = self.transport(completion())
        self.assertEqual(generate('Use the evidence.', 'Evidence [1]: code 42. Question: code?'), 'The synthetic code is 42 [1].')
        req = request.call_args.args[0]
        self.assertEqual(req.full_url,'https://generativelanguage.googleapis.com/v1beta/models/gemini-3.8-flash:generateContent')
        self.assertEqual(req.get_header('X-goog-api-key'),'test-only-not-a-real-key')
        self.assertNotIn('test-only-not-a-real-key',req.full_url)
        body = json.loads(req.data)
        self.assertEqual(body['systemInstruction']['parts'][0]['text'],'Use the evidence.')
        self.assertEqual(body['generationConfig']['maxOutputTokens'],2048)
        self.assertEqual(body['generationConfig']['thinkingConfig'],{'thinkingLevel':'low'})
        self.assertNotIn('tools',body)
        self.assertNotIn('files',body)
        self.assertEqual(request.call_args.kwargs['timeout'],45)

    def test_readiness_distinguishes_missing_key_without_probing_ollama_or_gemini(self):
        with patch('govassist.runtime.installed_models') as ollama, patch('govassist.gemini.build_opener') as remote:
            validate_configuration()
            status = runtime_readiness()
            self.assertTrue(status['ready'])
            self.assertIn('not probed',status['checks']['generation']['detail'])
            with patch.dict(os.environ,{'GEMINI_API_KEY':''}):
                self.assertFalse(runtime_readiness()['ready'])
                with self.assertRaises(RuntimeUnavailable):generate('system','prompt')
            ollama.assert_not_called()
            remote.assert_not_called()

    def test_invalid_configuration_is_rejected(self):
        for values in [{'GEMINI_MODEL':'https://invalid.test/key'}, {'GEMINI_MODEL':'../secret'},
                       {'GEMINI_REQUEST_TIMEOUT':'nan'}, {'GEMINI_REQUEST_TIMEOUT':'121'},
                       {'GEMINI_MAX_OUTPUT_TOKENS':'0'}, {'GEMINI_MAX_OUTPUT_TOKENS':'4097'}]:
            with self.subTest(values=values), patch.dict(os.environ,values), self.assertRaises(ValueError):
                validate_configuration()

    def test_missing_blocked_truncated_and_malformed_responses_are_not_answers(self):
        payloads = [{}, [], {'error':{'message':'do not leak'}}, {'promptFeedback':{'blockReason':'SAFETY'}},
                    completion('incomplete [1]', 'MAX_TOKENS'), completion('', 'STOP'),
                    {'candidates':[{'finishReason':'STOP','content':{'parts':[{'text':'private thinking','thought':True}]}}]}]
        for payload in payloads:
            with self.subTest(payload=payload), patch('govassist.gemini.build_opener') as opener:
                opener.return_value.open.return_value.__enter__.return_value.read.return_value=json.dumps(payload).encode()
                with self.assertRaises(RuntimeUnavailable):generate('system','prompt')
        for raw in [b'not-json', b'x'*(MAX_RESPONSE_BYTES+1)]:
            with patch('govassist.gemini.build_opener') as opener:
                opener.return_value.open.return_value.__enter__.return_value.read.return_value=raw
                with self.assertRaises(RuntimeUnavailable):generate('system','prompt')

    def test_http_errors_are_redacted_and_redirects_do_not_forward_credentials(self):
        for code in [400,401,403,404,429,503]:
            with self.subTest(code=code), patch('govassist.gemini.build_opener') as opener:
                opener.return_value.open.side_effect=HTTPError('https://example.invalid',code,'secret-provider-detail',{},io.BytesIO(b'test-only-not-a-real-key'))
                with self.assertRaises(RuntimeUnavailable) as caught:generate('system','prompt')
                self.assertNotIn('secret-provider-detail',str(caught.exception))
                self.assertNotIn('test-only-not-a-real-key',str(caught.exception))
        self.assertIsNone(NoRedirects().redirect_request(None,None,302,'',{},'https://untrusted.invalid'))
        with patch('govassist.gemini.build_opener') as opener:
            opener.return_value.open.side_effect=URLError('secret-provider-detail')
            with self.assertRaises(RuntimeUnavailable) as caught:generate('system','prompt')
            self.assertNotIn('secret-provider-detail',str(caught.exception))

    def test_large_evidence_is_rejected_before_network_call(self):
        with patch('govassist.gemini.build_opener') as opener:
            with self.assertRaises(RuntimeUnavailable):generate('system','x'*48001)
            opener.assert_not_called()

    def test_transport_failures_are_distinguishable_without_exposing_details(self):
        failures = [(TimeoutError('private-detail'), 'timed out'),
                    (URLError(TimeoutError('private-detail')), 'timed out'),
                    (URLError(socket.gaierror('private-detail')), 'hostname lookup'),
                    (URLError(ssl.SSLError('private-detail')), 'TLS connection'),
                    (ConnectionResetError('private-detail'), 'connection failed')]
        for error, expected in failures:
            with self.subTest(expected=expected), patch('govassist.gemini.build_opener') as opener:
                opener.return_value.open.side_effect = error
                with self.assertRaises(RuntimeUnavailable) as caught:
                    generate('system', 'prompt')
                self.assertIn(expected, str(caught.exception))
                self.assertNotIn('private-detail', str(caught.exception))

    def test_shared_answer_contract_uses_gemini_with_citations_and_falls_back(self):
        from govassist.pipeline import answer
        evidence=[{'chunk_id':'fixture','document_id':'fixture','title':'Synthetic fixture','page':1,'excerpt':'SYNTHETIC: code 42.', 'score':1, 'source_url':'https://example.gov.np/test','document_url':'/test'}]
        with patch('govassist.pipeline.gemini_generate',return_value='परीक्षण कोड ४२ हो [1]।') as model, patch('govassist.pipeline.ollama') as local:
            result=answer('परीक्षण कोड के हो?','ne',evidence,'lexical')
            self.assertEqual(result['mode'],'rag')
            self.assertEqual(result['generation_backend'],'gemini')
            self.assertEqual(result['generation_model'],'gemini-3.8-flash')
            self.assertEqual(result['sources'][0]['citation'],1)
            self.assertIn('Nepali',model.call_args.args[0])
            self.assertIn('code 42',model.call_args.args[1])
            local.assert_not_called()
        for generated in ['No citation.', 'Wrong source [99].']:
            with patch('govassist.pipeline.gemini_generate',return_value=generated):
                self.assertEqual(answer('code?','en',evidence,'lexical')['mode'],'extractive')
        with patch('govassist.pipeline.gemini_generate',side_effect=RuntimeUnavailable('Gemini rate limit or quota exceeded.')):
            result=answer('code?','en',evidence,'lexical')
            self.assertEqual(result['mode'],'extractive')
            self.assertIn('quota',result['warning'])
        with patch('govassist.pipeline.gemini_generate') as model:
            result=answer('unsupported?','en',[],'lexical')
            self.assertEqual(result['mode'],'no-evidence')
            model.assert_not_called()

    def test_hidden_setup_preserves_other_settings_and_writes_private_file(self):
        import tempfile
        from pathlib import Path
        from govassist.gemini import configure_env
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            (root/'govassist').mkdir()
            (root/'govassist/main.py').touch()
            path=root/'.env'
            path.write_text('DATABASE_URL=keep-this-value\nGENERATION_BACKEND=extractive\nGEMINI_API_KEY=old-test-value\n')
            with patch('sys.stdin.isatty',return_value=True), patch('getpass.getpass',return_value='new-test-key-only') as prompt, patch('builtins.print') as output:
                configure_env(path)
                prompt.assert_called_once()
                self.assertNotIn('new-test-key-only',str(output.call_args_list))
            self.assertIn('DATABASE_URL=keep-this-value',path.read_text())
            self.assertIn('GENERATION_BACKEND=gemini',path.read_text())
            self.assertEqual(path.read_text().count('GEMINI_API_KEY='),1)
            self.assertEqual(path.stat().st_mode & 0o777,0o600)
            self.assertEqual(list(root.glob('.env.gemini-*')),[])
            with patch('sys.stdin.isatty',return_value=False), self.assertRaises(ValueError):configure_env(path)

    def test_local_model_command_skips_ollama_in_gemini_only_mode(self):
        from govassist.models import main
        with patch('sys.argv',['models','check']), patch('govassist.models.wait_for_runtime') as local, patch('builtins.print'):
            main()
            local.assert_not_called()

if __name__ == '__main__': unittest.main()
