"""Bounded local-model client and generation-provider readiness checks."""
import importlib.util
import json
import math
import os
import re
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

DEFAULT_GEMINI_MODEL = 'gemini-3.5-flash-lite'

def gemini_model():
    model = os.getenv('GEMINI_MODEL', DEFAULT_GEMINI_MODEL).strip().removeprefix('models/')
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]{0,127}', model):
        raise ValueError('GEMINI_MODEL must be a model ID, not a URL or path.')
    return model

class RuntimeUnavailable(RuntimeError):
    pass

def validate_configuration():
    options = {'EMBEDDING_BACKEND': ('lexical', 'ollama', 'gemini'), 'GENERATION_BACKEND': ('extractive', 'ollama', 'gemini'),
               'VECTOR_BACKEND': ('sql', 'chroma'), 'OCR_BACKEND': ('disabled', 'paddle')}
    defaults = {'EMBEDDING_BACKEND': 'lexical', 'GENERATION_BACKEND': 'extractive', 'VECTOR_BACKEND': 'sql', 'OCR_BACKEND': 'disabled'}
    for key, values in options.items():
        if os.getenv(key, defaults[key]) not in values:
            raise ValueError(f'{key} must be one of {", ".join(values)}.')
    if os.getenv('GENERATION_BACKEND', 'extractive') == 'gemini':
        gemini_model()
        timeout = float(os.getenv('GEMINI_REQUEST_TIMEOUT', '45'))
        if not math.isfinite(timeout) or not 0 < timeout <= 120:
            raise ValueError('GEMINI_REQUEST_TIMEOUT must be greater than zero and at most 120 seconds.')
        output = int(os.getenv('GEMINI_MAX_OUTPUT_TOKENS', '2048'))
        if not 64 <= output <= 4096:
            raise ValueError('GEMINI_MAX_OUTPUT_TOKENS must be between 64 and 4096.')
    if os.getenv('EMBEDDING_BACKEND') == 'gemini':
        from .embeddings import embedding_model
        embedding_model()
        if int(os.getenv('EMBEDDING_DIMENSIONS', '768')) not in (768, 1536, 3072):
            raise ValueError('EMBEDDING_DIMENSIONS must be 768, 1536 or 3072.')
        timeout = float(os.getenv('GEMINI_EMBEDDING_TIMEOUT', '20'))
        if not math.isfinite(timeout) or not 0 < timeout <= 60:
            raise ValueError('GEMINI_EMBEDDING_TIMEOUT must be greater than zero and at most 60 seconds.')
    score = float(os.getenv('SEMANTIC_MIN_SCORE', '0.45'))
    if not math.isfinite(score) or not 0 <= score <= 1:
        raise ValueError('SEMANTIC_MIN_SCORE must be between zero and one.')
    if os.getenv('VECTOR_BACKEND', 'sql') == 'chroma' and os.getenv('EMBEDDING_BACKEND', 'lexical') not in ('ollama', 'gemini'):
        raise ValueError('Chroma requires a semantic embedding backend. Reindex after enabling embeddings.')
    if os.getenv('OCR_ENABLE_MKLDNN', 'false').lower() not in ('true', 'false'):
        raise ValueError('OCR_ENABLE_MKLDNN must be true or false.')
    threads = int(os.getenv('OCR_CPU_THREADS', '2'))
    if not 1 <= threads <= 64:
        raise ValueError('OCR_CPU_THREADS must be between 1 and 64.')
    side = int(os.getenv('OCR_DET_MAX_SIDE', '960'))
    if not 128 <= side <= 2048:
        raise ValueError('OCR_DET_MAX_SIDE must be between 128 and 2048.')
    url = urlparse(os.getenv('OLLAMA_URL', 'http://127.0.0.1:11434'))
    if url.scheme not in ('http', 'https') or not url.hostname or url.username or url.password or url.query or url.fragment:
        raise ValueError('OLLAMA_URL must be an HTTP(S) service URL without credentials, query or fragment.')
    for key, default in [('OLLAMA_REQUEST_TIMEOUT', '120'), ('OLLAMA_PROBE_TIMEOUT', '3')]:
        value = float(os.getenv(key, default))
        if not math.isfinite(value) or not 0 < value <= 600:
            raise ValueError(f'{key} must be a number greater than zero and at most 600.')

def endpoint(path):
    return os.getenv('OLLAMA_URL', 'http://127.0.0.1:11434').rstrip('/') + path

def request_json(path, payload=None, timeout=None):
    req = Request(endpoint(path), data=None if payload is None else json.dumps(payload).encode(),
                  headers={'Content-Type': 'application/json'})
    try:
        with urlopen(req, timeout=timeout or float(os.getenv('OLLAMA_REQUEST_TIMEOUT', '120'))) as response:
            raw = response.read(4 * 1024 * 1024 + 1)
        if len(raw) > 4 * 1024 * 1024:
            raise RuntimeUnavailable('Ollama response exceeded the supported size.')
        result = json.loads(raw)
        if not isinstance(result, dict) or result.get('error'):
            raise RuntimeUnavailable('Ollama returned an error or invalid response.')
        return result
    except (HTTPError, URLError, TimeoutError, OSError, ValueError) as error:
        raise RuntimeUnavailable('Ollama is unavailable or returned an invalid response. Check its address and installed models.') from error

def canonical_model(name):
    return name if ':' in name.rsplit('/', 1)[-1] else name + ':latest'

def installed_models(timeout=None):
    payload = request_json('/api/tags', timeout=timeout)
    if not isinstance(payload.get('models'), list):
        raise RuntimeUnavailable('Ollama returned an invalid model list.')
    return {canonical_model(item.get('name') or item.get('model', '')) for item in payload['models'] if isinstance(item, dict)}

def runtime_readiness():
    embedding = os.getenv('EMBEDDING_BACKEND', 'lexical')
    generation = os.getenv('GENERATION_BACKEND', 'extractive')
    needed = {}
    if embedding == 'ollama': needed['embeddings'] = os.getenv('EMBEDDING_MODEL', 'bge-m3')
    if generation == 'ollama': needed['generation'] = os.getenv('GENERATION_MODEL', 'qwen2.5:1.5b')
    checks = {}
    if needed:
        try:
            installed = installed_models(float(os.getenv('OLLAMA_PROBE_TIMEOUT', '3')))
            checks.update({key: {'ready': canonical_model(model) in installed, 'model': model,
                                  'detail': 'Model installed.' if canonical_model(model) in installed else 'Model is missing; run the model setup command.'}
                           for key, model in needed.items()})
        except RuntimeUnavailable:
            checks.update({key: {'ready': False, 'model': model, 'detail': 'Local model service is unreachable.'} for key, model in needed.items()})
    if generation == 'gemini':
        configured = bool(os.getenv('GEMINI_API_KEY', '').strip())
        checks['generation'] = {'ready': configured, 'provider': 'gemini', 'model': gemini_model(),
            'detail': 'Gemini key configured; remote access and quota are not probed.' if configured else 'Set GEMINI_API_KEY in the AI service environment.'}
    if embedding == 'gemini':
        from .embeddings import embedding_identity
        configured = bool(os.getenv('GEMINI_API_KEY', '').strip())
        checks['embeddings'] = {'ready': configured, 'provider': 'gemini', 'model': embedding_identity(),
            'detail': 'Gemini embedding key configured; remote access and quota are not probed.' if configured else 'Set GEMINI_API_KEY in the AI service environment.'}
    if os.getenv('VECTOR_BACKEND', 'sql') == 'chroma':
        available = importlib.util.find_spec('chromadb') is not None
        checks['vectors'] = {'ready': available, 'detail': 'Chroma package installed.' if available else 'Install the optional Chroma package.'}
    if os.getenv('OCR_BACKEND', 'disabled') == 'paddle':
        available = importlib.util.find_spec('paddleocr') is not None and importlib.util.find_spec('paddle') is not None
        checks['ocr'] = {'ready': available, 'detail': 'OCR packages installed; model execution is not probed.' if available else 'Install PaddleOCR and its PaddlePaddle runtime.'}
    return {'ready': all(check['ready'] for check in checks.values()), 'checks': checks,
            'probe': 'configuration/availability only; use the selected provider probe to verify inference'}

def pull_model(model, report=print):
    req = Request(endpoint('/api/pull'), data=json.dumps({'model': model, 'stream': True}).encode(), headers={'Content-Type': 'application/json'})
    previous = None
    try:
        with urlopen(req, timeout=120) as response:
            while True:
                line = response.readline(1024 * 1024 + 1)
                if not line: break
                if len(line) > 1024 * 1024: raise RuntimeUnavailable('Invalid model download response.')
                value = json.loads(line)
                if value.get('error'): raise RuntimeUnavailable(f'Model download failed for {model}.')
                status = value.get('status', '')
                if status != previous:
                    report(f'{model}: {status}')
                    previous = status
        if previous != 'success': raise RuntimeUnavailable(f'Model download did not complete for {model}.')
    except (HTTPError, URLError, TimeoutError, OSError, ValueError) as error:
        raise RuntimeUnavailable(f'Unable to download {model}. Check the local model service and network.') from error

def wait_for_runtime(seconds):
    deadline = time.monotonic() + seconds
    while True:
        try: return installed_models(timeout=2)
        except RuntimeUnavailable:
            if time.monotonic() >= deadline: raise
            time.sleep(min(1, max(0, deadline - time.monotonic())))
