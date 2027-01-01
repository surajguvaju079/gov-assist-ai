"""Explicit local-model download and inference checks; never runs on import."""
import argparse
import json
import os
from .runtime import RuntimeUnavailable, canonical_model, installed_models, pull_model, request_json, validate_configuration, wait_for_runtime

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['check', 'pull'])
    parser.add_argument('--wait', type=int, default=0, choices=range(0, 601), metavar='SECONDS')
    parser.add_argument('--probe', action='store_true', help='Run a real embedding and a short cited generation after checking installed models')
    args = parser.parse_args()
    try:
        validate_configuration()
        embedding = os.getenv('EMBEDDING_MODEL', 'bge-m3')
        generation = os.getenv('GENERATION_MODEL', 'qwen2.5:1.5b')
        needed = []
        if os.getenv('EMBEDDING_BACKEND', 'lexical') == 'ollama': needed.append(embedding)
        if os.getenv('GENERATION_BACKEND', 'extractive') == 'ollama': needed.append(generation)
        if not needed:
            print('No Ollama models are required by the selected backends.')
            if os.getenv('GENERATION_BACKEND') == 'gemini':
                print('Use python -m govassist.gemini --probe to verify Gemini generation.')
            if os.getenv('EMBEDDING_BACKEND') == 'gemini':
                print('Use python -m govassist.embeddings probe to verify multilingual embeddings.')
            return
        installed = wait_for_runtime(args.wait)
        if args.action == 'pull':
            for model in dict.fromkeys(needed):
                if canonical_model(model) not in installed: pull_model(model)
                else: print(f'{model}: already installed')
            installed = installed_models()
        missing = [model for model in needed if canonical_model(model) not in installed]
        if missing: raise RuntimeUnavailable('Missing models: ' + ', '.join(missing) + '. Run python -m govassist.models pull.')
        print('Configured Ollama models are installed.')
        if args.probe:
            checks = {'note': 'Runtime check only; not a government-answer quality evaluation.'}
            if os.getenv('EMBEDDING_BACKEND', 'lexical') == 'ollama':
                from .pipeline import embed
                checks['embedding_dimensions'] = len(embed(['This is a local GovAssist embedding check.'])[0])
            if os.getenv('GENERATION_BACKEND', 'extractive') == 'ollama':
                response = request_json('/api/chat', {'model': generation, 'stream': False, 'keep_alive': 0,
                    'messages': [{'role': 'system', 'content': 'Answer only from the evidence. Include the evidence citation.'},
                                 {'role': 'user', 'content': 'Evidence [1]: This is a synthetic runtime test. The code is 42. Question: What is the code?'}],
                    'options': {'temperature': 0, 'num_predict': 80}})
                content = response.get('message', {}).get('content', '')
                if '42' not in content or '[1]' not in content:
                    raise RuntimeUnavailable('Generation ran, but the simple cited-answer probe failed. Inspect the configured model.')
                checks['generation_probe'] = 'passed'
            print(json.dumps(checks))
    except (RuntimeUnavailable, ValueError) as error:
        parser.exit(1, str(error) + '\n')
if __name__ == '__main__': main()
