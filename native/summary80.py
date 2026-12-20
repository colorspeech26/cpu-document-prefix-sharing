import json,statistics
from pathlib import Path
from scoring import norm,f1
refs=json.loads(Path('refs80.json').read_text())
out={}
for model in ('small','qwen'):
 d=[json.loads(l) for l in Path('stage80_'+model+'_rows.jsonl').read_text().splitlines()]
 assert len(d)==72 and len({(r['cap'],r['id']) for r in d})==72
 out[model]={}
 for s in ('reuse','mostly_unique'):
  base={r['id']:r for r in d if r['cap']==1 and r['suite']==s}
  def exact(x):
    return x['stopped'] and any(norm(x['answer'])==norm(v) for v in refs[x['id']]['refs'])
  def score(x):return max(f1(x['answer'],v) for v in refs[x['id']]['refs'])
  out[model][s]={}
  for k in (1,2,4):
   a=[r for r in d if r['cap']==k and r['suite']==s]
   t=sum(r['wall_s'] for r in a)
   out[model][s][k]=dict(n=len(a),s=t,ratio=sum(r['wall_s'] for r in base.values())/t,
       prefill_s=sum(r['prefix_s'] for r in a),copy_s=sum(r['copy_s'] for r in a),hits=sum(r['hit'] for r in a),
       equal=sum((r['tokens'],r['stopped'])==(base[r['id']]['tokens'],base[r['id']]['stopped']) for r in a),
       exact=sum(exact(r) for r in a),f1=statistics.mean(score(r) for r in a),
       ttft_max=max(r['ttft_s'] for r in a),wall_max=max(r['wall_s'] for r in a),
       max_live_serialized_mib=max(r['reserved_state_serialized_bytes'] for r in a)/2**20)
Path('stage80_summary.json').write_text(json.dumps(out,indent=2))
print(json.dumps(out))
