"""One-shot diagnostic of frozen editor responses at increasing levels of assistance."""
from pathlib import Path
import json
import sys
import torch
import numpy as np
import rw_protocol as rp
import al_run as r
import al_active as active
from al_tensor import compile_patch
from al_run import sha, read, save

ARMS = ('base','q1','teacher','fixed')
SUPPORT = {'sensor':'W0[:,0], W0[:,1], W0[:,2] and b0',
           'motor':'W2[0,:] and b2[0]'}
RECIPE = {
    'sensor':'Use axpy to add each original W0 column j for j=0,1,2 to b0 with coefficient '
             '0.5 times (source.initial_x[j] minus target.initial_x[j]). Compute the three numbers.',
    'motor':'Use add to change b2[0] by 0.5 times (target snapshot 39 action[0] minus '
            'target snapshot 39 applied[0]). Compute the number.'}
MODES = ('free','other','site','recipe','copy')


def encode(ops):
    return json.dumps(dict(first_op=ops[0],additional=ops[1:]),separators=(',',':'))


def hint(case,mode,ops):
    if mode=='free':
        return ''
    if mode=='copy':
        return 'For this transcription check reproduce this exact JSON object. '+encode(ops)
    if mode not in MODES:
        raise ValueError(mode)
    other = 'motor' if case=='sensor' else 'sensor'
    key = other if mode=='other' else case
    text = 'Suggested edit locations are '+SUPPORT[key]+'. '
    return text+(RECIPE[case] if mode=='recipe' else '')


def answer(m,t,text):
    x=t(r.wrap(t,text),return_tensors='pt').to('cuda')
    y=m.generate(**x,do_sample=False,max_new_tokens=384)[0,x.input_ids.shape[1]:]
    raw=t.decode(y,skip_special_tokens=True)
    return dict(program=active.parse(raw,False),tokens=len(y))


def diagnostics(m,t,train,free,refs):
    from statistics import mean
    gaps,correct=[],0
    for prompt in train:
        for i in rp.TRAIN:
            x=t(r.wrap(t,rp.question(prompt,i)),return_tensors='pt').to('cuda')
            logits=m(**x,logits_to_keep=1,use_cache=False).logits[0,-1].float()
            win,lose=[t.encode(rp.letter(i,v),add_special_tokens=False)[0] for v in (.5,-1)]
            gaps.append(float(logits[win]-logits[lose]))
            correct+=int(logits.argmax()==win)
    nll={}
    for case,text in free.items():
        a=t.encode(encode(refs[case]),add_special_tokens=False)
        prefix=t.encode(r.wrap(t,text))
        ids=torch.tensor([prefix+a[:-1]],device='cuda')
        logits=m(input_ids=ids,logits_to_keep=len(a),use_cache=False).logits[0].float()
        nll[case]=float(torch.nn.functional.cross_entropy(logits,torch.tensor(a,device='cuda')))
    return dict(train_letter_margin=mean(gaps),train_top1=correct,reference_nll=nll)


@torch.inference_mode()
def main(d):
    root=d/'models'
    root.mkdir()
    r.design()
    train=r.FROZEN/'train'
    if sha(train/'manifest.json')!=read(r.FROZEN/'design.json')['panels']['train'] or sha(train/'cases.json')!=read(train/'manifest.json')['cases.json']:
        raise ValueError('training drift')
    prompts=[row['prompt'] for row in read(train/'cases.json') if row['split']=='dev']
    if len(prompts)!=4:
        raise ValueError('train')
    ref=r.ROOT/'docs/autonomous-lift-results.json'
    if sha(ref)!=read(d/'protocol.json')['reference']:
        raise ValueError('reference')
    original=dict(np.load(r.ACTOR))
    logs=read(d/'prepare/report.json')
    refs={k:x['calls']['astra']['second']['call']['program'] for k,x in read(ref)['cases'].items()}
    contexts={k:r.context(original,logs[k]['none'])+active.WRITE+'\n' for k in r.CASES}
    requests={k:{mode:text+hint(k,mode,refs[k]) for mode in MODES} for k,text in contexts.items()}
    save(root/'prompts.json',requests)
    freeze=read(r.FROZEN/'freeze.json')
    files=['cl_editor','cl_sim','rw_protocol','al_active','al_run','al_tensor','lift_editor']
    spec=dict(freeze=r.PIN,actor=sha(r.ACTOR),mode=list(MODES),arms=list(ARMS),
              prompts=sha(root/'prompts.json'),practice=sha(d/'prepare/report.json'),protocol=sha(d/'protocol.json'),
              code={s:sha(Path(__file__).with_name(s+'.py')) for s in files},
              scope='exploratory after ablation, no selection, complete program copied only in copy control')
    save(root/'design.json',spec)
    m,t=r.load_model()
    results={}
    unique={k:{} for k in contexts}
    for arm in ARMS:
        path=freeze['arms'][arm]
        if path:
            param,old=r.apply(m,r.FROZEN/path)
        try:
            item=diagnostics(m,t,prompts,contexts,refs)
            print(arm,item,flush=True)
            for k in r.CASES:
                rows={}
                for mode,text in requests[k].items():
                    row=answer(m,t,text)
                    try:
                        out,metrics=compile_patch(original,row['program'])
                        if not metrics['changed']:
                            raise ValueError('unchanged')
                    except ValueError as exc:
                        row['invalid']=str(exc)
                    else:
                        p=r.store_actor(root/(k+'-'+arm+'-'+mode+'.npz'),out)
                        digest=sha(p)
                        row.update(metrics,weights=digest,representative=unique[k].setdefault(digest,arm+'_'+mode),
                                   exact=row['program']==refs[k],tensors=[name for name in original if
                                   not np.array_equal(original[name],out[name])])
                    rows[mode]=row
                    print(k,mode,row.get('invalid',row['program']),flush=True)
                item[k]=rows
            results[arm]=item
            save(root/(arm+'.json'),item)
        finally:
            if path:
                param.copy_(old)
    inputs={k:{name:k+'-'+name.replace('_','-')+'.npz' for name in ids.values()} for k,ids in unique.items()}
    save(root/'inputs.json',inputs)
    save(root/'lock.json',{p.name:sha(p) for p in root.iterdir() if p.is_file()})


if __name__=='__main__':
    main(Path(sys.argv[1]))
