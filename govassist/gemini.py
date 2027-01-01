"""Server-only Gemini text adapter. Sends no files, account data or API-key URLs."""
import argparse
import getpass
import json
import os
import shlex
import socket
import ssl
import sys
import tempfile
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener
from .runtime import RuntimeUnavailable, gemini_model, validate_configuration

MAX_RESPONSE_BYTES = 1024 * 1024

class NoRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        # Never forward the API-key header to another origin via a redirect.
        return None


def generate(system, prompt):
    key = os.getenv('GEMINI_API_KEY', '').strip()
    if not key:
        raise RuntimeUnavailable('Gemini API key is not configured.')
    model = gemini_model()
    if len(system) + len(prompt) > 48000:
        raise RuntimeUnavailable('Retrieved evidence exceeds the configured Gemini request size limit.')
    payload = {
        'systemInstruction': {'parts': [{'text': system}]},
        'contents': [{'role': 'user', 'parts': [{'text': prompt}]}],
        'generationConfig': {
            'temperature': 0.2,
            'maxOutputTokens': int(os.getenv('GEMINI_MAX_OUTPUT_TOKENS', '2048')),
        },
    }
    # The default model supports low thinking; leave other models' settings alone.
    if model == 'gemini-3.8-flash':
        payload['generationConfig']['thinkingConfig'] = {'thinkingLevel': 'low'}
    # No tools, Google Search, remote file uploads, or chat history are supplied.
    request = Request(f'https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent',
                      data=json.dumps(payload, ensure_ascii=False).encode(), method='POST',
                      headers={'Content-Type': 'application/json', 'x-goog-api-key': key})
    try:
        with build_opener(NoRedirects()).open(request, timeout=float(os.getenv('GEMINI_REQUEST_TIMEOUT', '45'))) as response:
            raw = response.read(MAX_RESPONSE_BYTES + 1)
        if len(raw) > MAX_RESPONSE_BYTES:
            raise RuntimeUnavailable('Gemini response exceeded the supported size.')
        result = json.loads(raw)
        if not isinstance(result, dict) or result.get('error') or result.get('promptFeedback', {}).get('blockReason'):
            raise RuntimeUnavailable('Gemini did not return an allowed text answer.')
        candidates = result.get('candidates', [])
        if not isinstance(candidates, list) or not candidates or not isinstance(candidates[0], dict):
            raise RuntimeUnavailable('Gemini returned no answer.')
        candidate = candidates[0]
        if candidate.get('finishReason') != 'STOP':
            raise RuntimeUnavailable('Gemini answer was blocked or incomplete.')
        parts = candidate.get('content', {}).get('parts', [])
        text = ''.join(part['text'] for part in parts if isinstance(part, dict)
                       and not part.get('thought') and isinstance(part.get('text'), str)).strip()
        if not text:
            raise RuntimeUnavailable('Gemini returned no answer text.')
        return text
    except HTTPError as error:
        detail = {400: 'Gemini rejected the request configuration.',
                  401: 'Gemini authentication failed.', 403: 'Gemini access is not authorized.',
                  404: 'The configured Gemini model is unavailable for this API key.',
                  429: 'Gemini rate limit or quota exceeded.'}.get(error.code, 'Gemini service unavailable.')
        # Do not propagate provider error bodies, request headers or credentials.
        status = error.code
        error.close()
        raise RuntimeUnavailable(f'{detail} (HTTP {status})') from None
    except (TimeoutError, URLError, OSError) as error:
        reason = error.reason if isinstance(error, URLError) else error
        if isinstance(reason, TimeoutError):
            detail = 'Gemini request timed out. Check connectivity and GEMINI_REQUEST_TIMEOUT.'
        elif isinstance(reason, socket.gaierror):
            detail = 'Gemini hostname lookup failed. Check the AI server DNS and internet connection.'
        elif isinstance(reason, ssl.SSLError):
            detail = 'Gemini TLS connection failed. Check the AI server certificate trust and proxy configuration.'
        else:
            detail = 'Gemini connection failed. Check the AI server internet connection and proxy configuration.'
        raise RuntimeUnavailable(detail) from None
    except (ValueError, TypeError, KeyError, AttributeError):
        raise RuntimeUnavailable('Gemini returned an invalid response or request configuration is invalid.') from None



def configure_env(path=Path('.env')):
    """Ask for a key in the operator's own terminal and atomically save it."""
    if not sys.stdin.isatty():
        raise ValueError('Use an interactive terminal to enter the API key privately.')
    if not (path.parent / 'govassist' / 'main.py').is_file():
        raise ValueError('Run this command from gov-assist-ai.')
    key = getpass.getpass('Gemini API key (hidden): ').strip()
    if not key or len(key) > 4096 or any(character.isspace() for character in key):
        raise ValueError('The API key must be a nonempty single value without whitespace.')
    text = path.read_text() if path.exists() else ''
    lines = [line for line in text.splitlines() if not line.startswith(('GEMINI_API_KEY=', 'GENERATION_BACKEND='))]
    lines.extend(['GENERATION_BACKEND=gemini', 'GEMINI_API_KEY=' + shlex.quote(key)])
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, prefix='.env.gemini-', delete=False) as out:
            temporary = Path(out.name)
            out.write('\n'.join(lines) + '\n')
        os.chmod(temporary, 0o600)
        os.replace(temporary, path)
    finally:
        if temporary and temporary.exists(): temporary.unlink()
    print('Gemini key saved in the local AI .env file. Export .env and restart the AI service. No key was printed.')


def main():
    parser = argparse.ArgumentParser(description='Check Gemini configuration or make an explicit synthetic generation probe.')
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--probe', action='store_true', help='Make one real Gemini request using synthetic evidence only.')
    action.add_argument('--configure', action='store_true', help='Enter the key privately and save it in the local AI .env file.')
    args = parser.parse_args()
    try:
        if args.configure:
            configure_env()
            return
        validate_configuration()
        if os.getenv('GENERATION_BACKEND', 'extractive') != 'gemini':
            raise RuntimeUnavailable('Select GENERATION_BACKEND=gemini before probing.')
        model = gemini_model()
        if not os.getenv('GEMINI_API_KEY', '').strip():
            raise RuntimeUnavailable('Set GEMINI_API_KEY locally in gov-assist-ai/.env, export it, then retry.')
        if args.probe:
            from .pipeline import answer
            evidence = [{'chunk_id':'probe', 'document_id':'probe', 'title':'Synthetic runtime fixture',
                         'page':1, 'excerpt':'SYNTHETIC TEST ONLY: the verification code is 42.', 'score':1,
                         'source_url':'https://example.gov.np/synthetic-test', 'document_url':'/synthetic-test'}]
            result = answer('What is the verification code?', 'en', evidence, 'lexical')
            if result['mode'] != 'rag':
                # The pipeline warning contains only our sanitized adapter errors.
                raise RuntimeUnavailable('Gemini probe failed. ' + result['warning'])
            if result['mode'] != 'rag' or '42' not in result['answer'] or '[1]' not in result['answer']:
                raise RuntimeUnavailable('Gemini generation/citation probe failed. Check configuration, quota and model access.')
            print(json.dumps({'provider':'gemini', 'model':model, 'generation_probe':'passed',
                              'note':'Synthetic runtime/citation check only; not an answer-quality evaluation.'}))
        else:
            print(json.dumps({'provider':'gemini', 'model':model, 'key_configured':True,
                              'remote_verified':False, 'next':'Run python -m govassist.gemini --probe'}))
    except RuntimeUnavailable as error:
        parser.exit(1, str(error) + '\n')
    except KeyboardInterrupt:
        parser.exit(130, '\nGemini setup cancelled.\n')
    except (ValueError, OSError, EOFError):
        parser.exit(1, 'Gemini setup/check failed. Run from gov-assist-ai in a terminal; check the local API key, model, timeout and quota configuration. No secret was printed.\n')

if __name__ == '__main__': main()
