"""Observe Q0, send failures to Astra, then independently test programs and mutations."""
import sys
from pt_common import *


def brief(rows):
    return {k:{a:(x.get('outcomes') or 'invalid') for a,x in v.items()} for k,v in rows.items()}


def run(d):
    r.design()
    calls=d/'calls'
    calls.mkdir()
    data=read(d/'practice/report.json')
    prompts={k:prompt(data[k]['original']) for k in DEV}
    save(d/'development.json',dict(prompts=prompts,practice=sha(d/'practice/report.json'),
        code={n:sha(Path(__file__).with_name(n+'.py')) for n in
              ('pt_sim','pt_common','pt_demo','al_tensor','al_run','lift_editor','recursive_inference','alter_editor_pilot')},
        criterion='target >=5/6, improvement vs original, no source loss and strictly worse minimum for one-change negative',
        budget='4 demonstrations plus 4 revisions, 2 outer Astra calls, 5 direct reference calls, subscription'))
    m,t=r.load_model()
    actions={k:dict(original=[],base=local(m,t,p,calls/(k+'-base.json'))) for k,p in prompts.items()}
    scores0=batch(d,'baseline',actions)
    print(brief(scores0),flush=True)
    check={}
    for k,p in prompts.items():
        request=p+'\nTeach the robot editor. Here is its attempt and the paired results [target,source] out of six. '+compact(scores0[k])+'. Supply a better complete, compact program from the original weights. Prefer a minimal intervention that preserves source performance. Use only the specified JSON object.'
        ans=astra(request,calls/(k+'-demo.json'))
        try:
            compile_patch(dict(np.load(ACTOR)),ans)
            neg=flip(ans)
        except ValueError:
            neg=None
        check[k]=dict(original=[],demo=ans,demo_flip=neg)
        print(k,ans,flush=True)
    results=batch(d,'demo',check)
    print(brief(results),flush=True)


if __name__=='__main__':
    run(Path(sys.argv[1]).resolve())
