"""Fixed CPU serving traces from newly sampled public SQuAD docs. Repeated and unique spectra."""
import json, random
from pathlib import Path
src=json.loads(Path('squad_validation.json').read_text())['data']
r=random.Random(921477)
r.shuffle(src)
sample=[]
for a in src:
    c=[p for p in a['paragraphs'] if 450<=len(p['context'])<=990 and p['context'].isascii() and len(p['qas'])>=3]
    r.shuffle(c)
    for p in c:
        q=[q for q in p['qas'] if q['question'].isascii() and q['answers'] and all(aa['text'].isascii() for aa in q['answers'])]
        if len(q)<3:continue
        qq=r.sample(q,3)
        sample.append((p['context'],qq));break
    if len(sample)==12:break
assert len(sample)==12
data=[('reuse','AABCBCADBEFD'),('mostly_unique','ABCDEFGHIAJK')]
rows=[];refs={}
for typ,trace in data:
    freq={}
    for i,c in enumerate(trace):
        d=ord(c)-65; k=freq.get(c,0);freq[c]=k+1
        ctx,qq=sample[d];q=qq[k]
        rid=f'{typ}_{i}'
        rows.append('\t'.join([typ,rid,c,' '.join(ctx.split()),' '.join(q['question'].split())]))
        refs[rid]={'question':q['id'],'refs':[a['text'] for a in q['answers']]}
Path('spec80.tsv').write_text('\n'.join(rows)+'\n')
Path('refs80.json').write_text(json.dumps(refs,indent=2))
