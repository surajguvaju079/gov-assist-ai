"""Evaluate retrieval against human-labelled PDF pages; does not invent LLM quality scores."""
import argparse
import json
import statistics
import time
from urllib.request import Request, urlopen

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('dataset',help='JSONL: question, language, expected [{document_id,page}]')
    parser.add_argument('--base-url',default='http://127.0.0.1:8000')
    args=parser.parse_args()
    rows=[]
    with open(args.dataset) as source:
        for line in source:
            if not line.strip(): continue
            item=json.loads(line)
            expected={(value['document_id'],value['page']) for value in item['expected']}
            if not expected: raise ValueError('Each evaluation question needs at least one human-labelled source page.')
            request=Request(args.base_url.rstrip('/')+'/search',data=json.dumps({'question':item['question'],'language':item.get('language','en'),'limit':4}).encode(),headers={'Content-Type':'application/json'})
            start=time.perf_counter()
            with urlopen(request,timeout=150) as response: result=json.load(response)
            elapsed=(time.perf_counter()-start)*1000
            actual={(value['document_id'],value['page']) for value in result['results']}
            hits=len(actual & expected)
            rows.append({'question':item['question'],'precision_at_4':hits/len(actual) if actual else 0,'recall_at_4':hits/len(expected),'retrieval_ms':round(elapsed,2),'mode':result['retrieval_mode']})
    if not rows: raise ValueError('The evaluation set is empty.')
    print(json.dumps({'questions':rows,'macro_precision_at_4':statistics.mean(r['precision_at_4'] for r in rows),'macro_recall_at_4':statistics.mean(r['recall_at_4'] for r in rows),'mean_retrieval_ms':statistics.mean(r['retrieval_ms'] for r in rows),'note':'Faithfulness and answer relevance require separate human or validated model evaluation.'},indent=2,ensure_ascii=False))
if __name__=='__main__': main()
