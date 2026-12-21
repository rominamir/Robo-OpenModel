"""Greedy replay diagnoses validation errors only. Do not retain free text."""
import sys
from pt_eval import check, queries,DEV,TEST
from pt_common import *
import torch


def classify(text):
    try:
        obj=json.loads(text,object_pairs_hook=unique)
    except (ValueError,RecursionError):
        return 'invalid JSON or duplicate keys'
    if obj==[]:
        return 'bare empty array'
    if type(obj) is not dict or set(obj)!={'ops'} or type(obj['ops'])!=list:
        return 'wrong envelope'
    try:
        compile_patch(dict(np.load(ACTOR)),obj['ops'])
    except ValueError as exc:
        return 'invalid instruction: '+str(exc)
    return 'valid'


@torch.inference_mode()
def replay(d):
    check(d)
    m,t=r.load_model()
    report={}
    for arm in ('base','letter'):
        if arm=='letter':
            r.apply(m,r.FROZEN/'teacher.safetensors')
        for k,p in queries(d).items():
            if arm=='letter' and k in DEV:
                continue
            stored=read(d/'deployment'/(k+'-'+arm+'.json'))
            inp=t(r.wrap(t,p),return_tensors='pt').to('cuda')
            n=inp.input_ids.shape[1]
            y=m.generate(**inp,do_sample=False,max_new_tokens=256)[0,n:]
            text=t.decode(y,skip_special_tokens=True)
            if dict(program=parse(text),input_tokens=n,output_tokens=len(y))!=stored:
                raise ValueError('inconsistent replay')
            report[k+'-'+arm]=dict(tokens=len(y),status=classify(text))
    return dict(freeze=sha(d/'freeze.json'),code=sha(__file__),rows=report)


if __name__=='__main__':
    out=replay(Path(sys.argv[1]))
    save(Path(sys.argv[2]),out)
    print(out)
