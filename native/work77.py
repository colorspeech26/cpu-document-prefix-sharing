"""Generate an A/B input: new public documents; three independent questions per shared context."""
from pathlib import Path
import json, random
data=json.loads(Path('squad_validation.json').read_text())['data']
rng=random.Random(274431);rng.shuffle(data)
rng2=random.Random(324474)
out=[];ref={}
for a in data[24:]:
    pa=list(a['paragraphs']);rng2.shuffle(pa)
    for p in pa:
        doc=' '.join(p['context'].split())
        if not (270<=len(doc)<=530) or not doc.isascii():continue
        qq=[q for q in p['qas'] if q['question'].isascii() and q['answers'] and len(q['question'].split())<=18 and all(x['text'].isascii() for x in q['answers'])]
        if len(qq)<3:continue
        choose=rng2.sample(qq,3);ids=[q['id'] for q in choose]
        id='x'+str(len(out));fields=[id,doc]+[' '.join(q['question'].split()) for q in choose]
        out.append('\t'.join(fields));ref[id]=[{ 'id':q['id'],'answers':[x['text'] for x in q['answers']]} for q in choose]
        break
    if len(out)==6: break
assert len(out)==6
Path('spec77.tsv').write_text('\n'.join(out)+'\n')
Path('references77.json').write_text(json.dumps(ref,indent=2))
