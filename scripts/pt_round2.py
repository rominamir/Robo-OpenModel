"""Same revised evidence and Q1, differing authors and direct-update controls."""
import sys
from pt_revise import counterfactuals
from pt_fit import *
from rw_edit import shuffled


def accepted(d):
    examples={}
    review=scores(d,'review')
    revisions=scores(d,'revision')
    for k in DEV:
        arms=revisions[k]
        winner=arms['revision']
        answer=read(d/'calls'/(k+'-revision.json'))['program']
        if winner['program']!=answer or not good(winner,arms['original']):
            raise ValueError('unverified demonstration '+k)
        inferior=[]
        for arm,ops in counterfactuals(answer).items():
            row=arms[arm]
            if row['program']!=ops:
                raise ValueError('wrong mutation')
            if ('outcomes' in row and min(row['outcomes'])<min(winner['outcomes'])
                    and ops not in inferior):
                inferior.append(ops)
        if not inferior:
            raise ValueError('no causal contrast')
        attempt=review[k]['q1']
        if ('outcomes' in attempt and min(attempt['outcomes'])<min(winner['outcomes'])
                and attempt['program'] not in inferior):
            inferior.append(attempt['program'])
        examples[k]=dict(positive=answer,negatives=inferior,source='revision')
    return examples


def author_request(d,ex):
    return guidance(ex,{s:evidence(scores(d,s)) for s in ('review','revision')},
                    dict(q1=read(d/'q1.json')['gains'],first_cases=list(read(d/'examples1.json')),
                         passes=2,notes='One previous program generalized indiscriminately. Demonstrations have now been revised.'))


@torch.inference_mode()
def run(d):
    ex=accepted(d)
    req=author_request(d,ex)
    calls=d/'calls'
    save(d/'examples2.json',ex)
    gains={'teacher':astra(req,calls/'author2.json',True)}
    m,t=r.load_model()
    gains['parent']=local(m,t,req,calls/'parent2.json',True)
    w,orig=r.apply(m,d/'q1.safetensors')
    parent=w.clone()
    gains['self']=local(m,t,req,calls/'self2.json',True)
    gains['unit']=dict.fromkeys(TEACH,1.)
    gains['positive']=dict.fromkeys(TEACH,1.)
    save(d/'authors.json',gains)
    print(gains,flush=True)
    prompts=read(d/'development.json')['prompts']
    for name,g in gains.items():
        if g is None:
            continue
        training=ex if name!='positive' else {k:dict(v,negatives=[]) for k,v in ex.items()}
        candidate,history=adjust(m,t,prompts,training,g,orig,parent)
        save(d/(name+'.history.json'),history)
        write(d,name,orig,parent,candidate,g)
        if name=='teacher':
            write(d,'noise',orig,parent,shuffled(parent,candidate),None)
        if not torch.equal(w,parent):
            raise ValueError('parent drift')
    w.copy_(orig)
    print('Checkpoints ready')


if __name__=='__main__':
    run(Path(sys.argv[1]).resolve())
