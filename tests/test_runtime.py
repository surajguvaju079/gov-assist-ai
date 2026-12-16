import os
import unittest
from unittest.mock import patch
from urllib.error import URLError
from govassist.runtime import RuntimeUnavailable, canonical_model, request_json, runtime_readiness, validate_configuration, pull_model

class RuntimeChecks(unittest.TestCase):
    def test_exact_model_aliases_and_missing_model(self):
        self.assertEqual(canonical_model('bge-m3'), 'bge-m3:latest')
        self.assertEqual(canonical_model('qwen2.5:1.5b'), 'qwen2.5:1.5b')
        with patch.dict(os.environ, {'EMBEDDING_BACKEND':'ollama','GENERATION_BACKEND':'ollama','VECTOR_BACKEND':'sql','OCR_BACKEND':'disabled'}):
            with patch('govassist.runtime.installed_models', return_value={'bge-m3:latest','qwen2.5:1.5b'}): self.assertTrue(runtime_readiness()['ready'])
            with patch('govassist.runtime.installed_models', return_value={'bge-m3:latest','qwen2.5:7b'}):
                result=runtime_readiness(); self.assertFalse(result['ready']); self.assertTrue(result['checks']['embeddings']['ready']); self.assertFalse(result['checks']['generation']['ready'])
    def test_offline_and_baseline(self):
        with patch.dict(os.environ, {'EMBEDDING_BACKEND':'ollama','GENERATION_BACKEND':'extractive','VECTOR_BACKEND':'sql','OCR_BACKEND':'disabled'}):
            with patch('govassist.runtime.installed_models', side_effect=RuntimeUnavailable('offline')): self.assertFalse(runtime_readiness()['ready'])
        with patch.dict(os.environ, {'EMBEDDING_BACKEND':'lexical','GENERATION_BACKEND':'extractive','VECTOR_BACKEND':'sql','OCR_BACKEND':'disabled'}):
            with patch('govassist.runtime.installed_models') as probe: self.assertTrue(runtime_readiness()['ready']); probe.assert_not_called()
    def test_invalid_settings(self):
        for values in [{'EMBEDDING_BACKEND':'typo'}, {'VECTOR_BACKEND':'chroma','EMBEDDING_BACKEND':'lexical'}, {'OLLAMA_URL':'file:///tmp/model'}, {'OLLAMA_REQUEST_TIMEOUT':'nan'}, {'OLLAMA_PROBE_TIMEOUT':'0'}, {'OCR_ENABLE_MKLDNN':'yes'}, {'OCR_CPU_THREADS':'0'}, {'OCR_DET_MAX_SIDE':'64'}]:
            with patch.dict(os.environ,values), self.assertRaises(ValueError): validate_configuration()
    def test_http_errors_and_invalid_responses(self):
        with patch('govassist.runtime.urlopen',side_effect=URLError('offline')), self.assertRaises(RuntimeUnavailable): request_json('/api/tags')
        for body in [b'not json',b'[]',b'{"error":"model missing"}',b'x'*(4*1024*1024+1)]:
            with patch('govassist.runtime.urlopen') as opener:
                opener.return_value.__enter__.return_value.read.return_value=body
                with self.assertRaises(RuntimeUnavailable): request_json('/api/tags')
    def test_pull_requires_completion(self):
        with patch('govassist.runtime.urlopen') as opener:
            opener.return_value.__enter__.return_value.readline.side_effect=[b'{"status":"downloading"}\n',b'']
            with self.assertRaises(RuntimeUnavailable): pull_model('bge-m3',report=lambda _:None)
        with patch('govassist.runtime.urlopen') as opener:
            opener.return_value.__enter__.return_value.readline.side_effect=[b'{"status":"success"}\n',b'']
            pull_model('bge-m3',report=lambda _:None)
if __name__=='__main__': unittest.main()
