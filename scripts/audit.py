#!/usr/bin/env python3
"""Audit published token pairs and optionally rescore from checksum-pinned SQuAD."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import statistics
import string

ROOT=Path(__file__).resolve().parents[1]
A=ROOT/'data/audit'
DATASET_SHA='95aa6a52d5d6a735563366753ca50492a658031da74f301ac5238b03966972c9'
MODELS=('small','qwen')
def check(ok, msg):
    if not ok:
        raise ValueError(msg)
def read(b):
    return json.loads(b.read_text(encoding='utf-8'))
def sha(b):
    return hashlib.sha256(b).hexdigest()
def norm(s):
    return ' '.join(re.sub(r'\b(a|an|the)\b',' ',''.join(c for c in s.lower() if c not in string.punctuation)).split())
def score(ans, refs):
    x=norm(ans).split()
    em=0
    best=0
    for ref in refs:
        y=norm(ref).split()
        em=max(em,int(x==y))
        overlap=sum((Counter(x)&Counter(y)).values())
        f1=(2*overlap/(len(x)+len(y))) if x and y else float(x==y)
        best=max(best,f1)
    return em,best
def parse_rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines() if line.strip()]
def index(rows,keys):
    keys=list(keys)
    out={tuple(row[k] for k in keys):row for row in rows}
    check(len(out)==len(rows),'duplicated row keys')
    return out
def tokens(x):
    t=x['tokens']
    check(type(t) is list and all(type(n) is int and n>=0 for n in t),'invalid token list')
    check(isinstance(x['answer'],str),'invalid answer text')
    return t
def payload(h, key):
    rows=h[key]['rows']
    check(len(rows)==3 and [x['kind'] for x in rows]==['0','1','2'],f'{key}: expected three ordered questions')
    return rows
def semantic_e1(rows, ids, gold):
    pairs=[]
    for k,x in sorted(rows.items()):
        for q,a in zip(ids[k[0]],x['rows']):
            pairs.append(score(a['answer'],gold[q]))
    return sum(i[0] for i in pairs),statistics.mean(i[1] for i in pairs)
def check_e1(rows, ids):
    h=index(rows,('id','mode'))
    check(set(h)=={(k,m) for k in ids for m in (1,2,4)},'E1 missing or unexpected rows')
    for k,row in h.items():
        check('error' not in row,f'failed E1 row {k}')
        check(all(float(row[f])>=0 for f in ('wall_s','prefill_s','decode_s')),f'negative duration {k}')
        check(len(ids[k[0]])==3,f'wrong question map {k}')
        for a in payload(h,k):
            tokens(a)
    for k in ids:
        check(len({h[(k,m)]['prefix_n'] for m in (1,2,4)})==1,f'prefix budget mismatch: {k}')
    return h
def get_gold(path,ids):
    b=path.read_bytes()
    check(sha(b)==DATASET_SHA,'SQuAD v1.1 development JSON SHA-256 mismatch')
    needed={qid for l in ids['E1'].values() for qid in l}|set(ids['E2'].values())
    refs={}
    for art in json.loads(b)['data']:
        for p in art['paragraphs']:
            for q in p['qas']:
                if q['id'] in needed:
                    check(q['id'] not in refs,f"duplicate dataset id {q['id']}")
                    refs[q['id']]=[x['text'] for x in q['answers']]
    check(set(refs)==needed and all(refs.values()),'dataset missing question IDs or references')
    return refs
def close(a,b):
    return abs(a-b)<1e-8
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--squad',type=Path,help='local pinned Stanford SQuAD dev-v1.1 JSON; enables independent semantic scoring')
    parser.add_argument('--fixtures',type=Path,help='also verify four rebuilt fixture files, without distributing them')
    parser.add_argument('--rerun-dir',type=Path,help='E1 rerun JSONL directory; calculates output matches, not a hard equality gate')
    args=parser.parse_args()
    man=read(A/'manifest.json')
    ids=read(A/'sample_ids.json')
    expected=read(ROOT/'data/cpu_pairs.json')
    expected_res=read(ROOT/'data/resident_cache.json')
    tracked={f'stage{stage}_{m}_rows.jsonl' for stage in (77,80) for m in MODELS}
    check(set(man['artifacts'])==tracked,'unexpected archival manifest members')
    check(len(ids['E1'])==6 and len(ids['E2'])==24,'sample map dimensions')
    for f, meta in man['artifacts'].items():
        b=(A/f).read_bytes()
        check((sha(b),len(b),len(b.splitlines()))==(meta['sha256'],meta['bytes'],meta['rows']),f'{f}: integrity mismatch')
    if args.fixtures:
        for f,digest in man['fixture_sha256'].items():
            check(sha((args.fixtures/f).read_bytes())==digest,f'{f}: fixture changed')
        print('Fixture byte checks passed (four files).')
    gold=get_gold(args.squad,ids) if args.squad else None
    rsum=None
    if args.rerun_dir and (args.rerun_dir/'manifest.json').is_file():
        fresh=read(args.rerun_dir/'manifest.json')['artifacts']
        check(set(fresh)=={f'stage77_{m}_rows.jsonl' for m in MODELS},'rerun manifest population')
        for f, meta in fresh.items():
            b=(args.rerun_dir/f).read_bytes()
            check((sha(b),len(b),len(b.splitlines()))==(meta['sha256'],meta['bytes'],meta['rows']),f'{f}: rerun integrity mismatch')
        rsum=read(args.rerun_dir/'summary.json')
    for model in MODELS:
        E1=f'stage77_{model}_rows.jsonl'
        E2=f'stage80_{model}_rows.jsonl'
        h=check_e1(parse_rows(A/E1),ids['E1'])
        e1=expected[model]
        compare=0
        for d in e1['documents']:
            id=d['doc']
            for m in (1,2,4):
                x=h[(id,m)]
                check(x['prefix_n']==d['prefix_tokens'],'prefix mismatch')
                check(all(close(x[f],v) for f,v in d['modes'][str(m)].items()),'public timing record mismatch')
            b=payload(h,(id,2))
            for m,flag in ((1,'token_equal_vs_batched'),(4,'token_equal_vs_independent')):
                actual=[tokens(x)==tokens(y) for x,y in zip(b,payload(h,(id,m)))]
                check(actual==d[flag] and all(actual),f'E1 mismatch {model}/{id}/{m}')
                compare+=sum(actual)
        resident=index(parse_rows(A/E2),('suite','id','cap'))
        check({(i,c) for _,i,c in resident}=={(i,c) for i in ids['E2'] for c in (1,2,4)} and len(resident)==72,'E2 keys')
        cmp2=0
        for suit, caps in expected_res[model].items():
            for cap,e2 in caps.items():
                subset=[x for (s,_,c),x in resident.items() if s==suit and c==int(cap)]
                check(len(subset)==e2['n'],'E2 wrong population')
                check(close(sum(x['wall_s'] for x in subset),e2['s']),'E2 timing mismatch')
                check(sum(x['hit'] for x in subset)==e2['hits'],'E2 hit mismatch')
                equal=sum((tokens(x),x['stopped'])==(tokens(resident[(suit,x['id'],1)]),resident[(suit,x['id'],1)]['stopped']) for x in subset)
                check(equal==e2['equal']==len(subset),'E2 token or stop-flag mismatch')
                cmp2+=equal if cap!='1' else 0
                if gold:
                    s=[score(x['answer'],gold[ids['E2'][x['id']]]) for x in subset]
                    check(sum(y[0] for x,y in zip(subset,s) if x['stopped'])==e2['exact'],'E2 exact match mismatch')
                    check(close(statistics.mean(y[1] for y in s),e2['f1']),'E2 F1 mismatch')
        print(f'{model}: E1 {compare}/36 paired comparisons; E2 {cmp2}/48 token-and-stop paired comparisons.')
        if gold:
            for m in (1,2,4):
                em,f1=semantic_e1({k:x for k,x in h.items() if k[1]==m},ids['E1'],gold)
                check(em==e1['exact_match'],f'E1 EM mismatch {model}/{m}')
                print(f'  archived mode {m}: EM={em}/18, F1={f1:.6f}')
        if args.rerun_dir and (args.rerun_dir/E1).is_file():
            new=check_e1(parse_rows(args.rerun_dir/E1),ids['E1'])
            counts=[]
            for m in (1,4):
                counts.append(sum(tokens(x)==tokens(y) for k in ids['E1'] for x,y in zip(payload(new,(k,2)),payload(new,(k,m)))))
            archived=sum(tokens(x)==tokens(y) for k in new for x,y in zip(payload(new,k),payload(h,k)))
            sums={m:sum(r['wall_s'] for k,r in new.items() if k[1]==m) for m in (1,2,4)}
            if rsum:
                reported=rsum[model]
                check(all(close(sums[m],reported['wall_seconds'][str(m)]) for m in (1,2,4)),'rerun aggregate timing mismatch')
                check(close(sums[4]/sums[2],reported['baseline_C_over_B']),'rerun speedup mismatch')
                check([reported['new_sharing_vs_A_and_C'][str(m)] for m in (1,4)]==counts and reported['rerun_vs_archived_matched']==archived,'rerun equality summary mismatch')
            print(f'  Rerun: same-mode historical matches {archived}/54; new sharing vs A/C {counts[0]}/18, {counts[1]}/18; times={sums}; C/B={sums[4]/sums[2]:.5f}x')
            if gold:
                for m in (1,2,4):
                    em,f1=semantic_e1({k:x for k,x in new.items() if k[1]==m},ids['E1'],gold)
                    if rsum:
                        score_row=rsum[model]['em_f1'][str(m)]
                        check(close(em,score_row[0]) and close(f1,score_row[1]),'rerun semantic score mismatch')
                    print(f'  rerun mode {m}: EM={em}/18, F1={f1:.6f}')
        elif args.rerun_dir:
            print(f'  Rerun file absent: {E1}')
    print('Archived artifact integrity and complete pair audit: PASS.')
    if not gold:
        print('Semantic EM/F1 scoring not run; supply --squad with the exact official JSON.')
if __name__=='__main__':
    main()
