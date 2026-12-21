"""Pair audited practice results and independently check identities of proposal authors."""
import json
from pathlib import Path
import hashlib
import sys

def read(path):
    return json.loads(path.read_text())

def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def compare(d, transfer=False):
    rows=read(d/('final.json' if transfer else 'final.audit.json'))['arms']
    summary=read(d/'summary.json')['scores']
    reference=rows['base']['results']
    report={}
    for name,row in rows.items():
        if digest(d/name/'eval'/name/'practice/episodes.jsonl')!=row['records_sha256']:
            raise ValueError('changed episodes')
        if set(row['results'])!=set(reference): raise ValueError('coverage')
        case=dict(same_actions=0,gains=[],losses=[],scores=dict(new=0,a=0,anchor=0))
        for episode,record in row['results'].items():
            ref=reference[episode]
            if record['tier']!=ref['tier']: raise ValueError('invalid tier')
            case['scores'][record['tier']]+=record['strict']
            case['same_actions']+=int(ref['actions_sha256']==record['actions_sha256'])
            if record['strict']!=ref['strict']:
                case['gains' if record['strict'] else 'losses'].append(episode)
        if case['scores']!=summary[name]: raise ValueError('score disagreement')
        case['same_robot_weights']=row['adapter']==rows['base']['adapter']
        report[name]=case
    return report

def check_authors(d):
    base=read(d/'design.json')['base']
    first=read(d/'first.json')['checkpoint']
    authors={'first':base,'self2':first,'teacher2':base,'astra2':'gpt-6.3-astra','random2':'random:11'}
    report={}
    for name,expected in authors.items():
        if (d/(name+'.invalid.json')).exists():
            report[name]=read(d/(name+'.invalid.json'))
            continue
        parent=base if name=='first' else first
        source=read(d/('base.json' if name=='first' else 'first.json'))
        lineage=read(d/(name+'.lineage.json'))
        receipt=read(d/(name+'.weights.manifest.json'))
        child=read(d/(name+'.json'))
        if (lineage['target']!=parent or lineage['author']!=expected or
            receipt['original_sha256']!=base or receipt['parent_sha256']!=parent or
            receipt['candidate_sha256']!=child['checkpoint'] or child['checkpoint']==parent):
            raise ValueError('lineage mismatch')
        action=read(d/(('self2' if name=='random2' else name)+'_action.json'))
        choice=lineage['choice']
        if (choice!=action['program'] or
            name!='random2' and action.get('model',action.get('checkpoint'))!=expected):
            raise ValueError('author mismatch')
        layer=choice['layer']
        channels=source['channels'][str(layer)]
        n,m=channels['shape']
        patch,=receipt['patch']['edits']
        if (patch['tensor']!=f'model.language_model.layers.{layer}.mlp.down_proj.weight'
            or patch['operation']!='scale' or patch['values']!=[choice['scale']]*(16*n)
            or patch['indices']!=[r*m+c for r in range(n) for c in lineage['channels']]):
            raise ValueError('incorrect compilation')
        if name=='random2':
            if set(lineage['channels']) & set(channels['indices']): raise ValueError('random overlap')
            preview=None
        else:
            if lineage['channels']!=channels['indices']: raise ValueError('wrong channels')
            preview=next(p['program'] for p in source['previews'] if all(p[k]==v for k,v in choice.items()))
        report[name]=dict(author=expected,parent=parent,child=child['checkpoint'],choice=choice,
                          step=receipt['step'],cumulative=receipt['cumulative'],
                          changed_program=child['program']!=source['program'],
                          preview_match=preview==child['program'] if name!='random2' else None)
    return report

if __name__=='__main__':
    dev=Path(sys.argv[1])
    result=dict(authors=check_authors(dev),ss0=compare(dev))
    if len(sys.argv)>2:
        target=Path(sys.argv[2])
        for name,(_,sha) in read(target/'freeze.json')['ckpts'].items():
            if read(dev/(name+'.json'))['checkpoint']!=sha or read(target/(name+'.json'))['checkpoint']!=sha:
                raise ValueError('transfer weights changed')
        result['gs1']=compare(target,True)
    print(json.dumps(result,indent=2))
