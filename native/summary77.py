from pathlib import Path
import json
from scoring import norm,f1
refs=json.loads(Path('references77.json').read_text())
z={}
for scope in ('small','qwen'):
    ls=[json.loads(l) for l in Path('stage77_'+scope+'_rows.jsonl').read_text().splitlines()]
    a={(r['id'],r['mode']):r for r in ls}
    assert len(ls)==len(a)==18
    def q(r):
        return [any(norm(x['answer'])==norm(y) for y in refs[r['id']][j]['answers']) for j,x in enumerate(r['rows'])]
    def f(r):
        return [max(f1(x['answer'],y) for y in refs[r['id']][j]['answers']) for j,x in enumerate(r['rows'])]
    def t(r):return [x['tokens'] for x in r['rows']]
    out={}
    for mode in (1,2,4):
        ok=[r for r in ls if r['mode']==mode and 'error' not in r]
        pair={m:[(a[r['id'],m],r) for r in ok if 'error' not in a[r['id'],m]] for m in (1,4)}
        result={'good_documents':len(ok),'errors':[r['error'] for r in ls if r['mode']==mode and 'error' in r],
          's':sum(r['wall_s'] for r in ok),'prefill_s':sum(r['prefill_s'] for r in ok),'exact':sum(sum(q(r)) for r in ok)}
        for m,p in pair.items():
            if not p:continue
            result['vs'+str(m)]=dict(n=len(p)*3,speed=sum(r['wall_s'] for r,s in p)/sum(s['wall_s'] for r,s in p),
                 token_equal=sum(x==y for r,s in p for x,y in zip(t(r),t(s))),
                 lost_exact=sum(x and not y for r,s in p for x,y in zip(q(r),q(s))),
                 f1_delta=sum(y-x for r,s in p for x,y in zip(f(r),f(s)))/(3*len(p)))
        out[mode]=result
    z[scope]=out
print(json.dumps(z));Path('stage77_summary.json').write_text(json.dumps(z,indent=2))
