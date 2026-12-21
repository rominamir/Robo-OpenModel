"""Offline direct program update. No gradients and no changes to the robot compiler."""
from pt_common import *
from lift_patch import fit, bounded, capture, LAYER, tensor
from rw_edit import write
import torch


def target(ops):
    return compact({'ops':ops})


def categories(tokenizer,ops):
    text=target(ops)
    labels=['syntax']*len(text)
    pos=text.index('[')
    for op in ops:
        for j,value in enumerate(op):
            v=compact(value)
            pos=text.index(v,pos)
            role='operation' if j==0 else ('number' if j==len(op)-1 else 'tensor')
            labels[pos:pos+len(v)]=[role]*len(v)
            pos+=len(v)
    encoded=tokenizer(text,add_special_tokens=False,return_offsets_mapping=True)
    roles=[]
    for start,end in encoded.offset_mapping:
        roles.append(next((role for role in TEACH if role in labels[start:end]),'syntax'))
    return encoded.input_ids+[tokenizer.eos_token_id],roles+['syntax']


def divergence(a,b):
    return next(((i,x,y) for i,(x,y) in enumerate(zip(a,b)) if x!=y),None)


def records(m,t,prompt,ex):
    ids,roles=categories(t,ex['positive'])
    rms=[]
    def record(mod,args):
        rms.append(args[0][0,-len(ids):].float().square().mean(1).sqrt())
    norm=m.model.language_model.norm
    handle=norm.register_forward_pre_hook(record)
    try:
        keys,values,loss=capture(m,t,prompt,target(ex['positive']))
    finally:
        handle.remove()
    if len(ids)!=len(keys):
        raise ValueError('token alignment')
    # Penalize the failed continuation only where the causal prefixes still coincide.
    penalties=[]
    for neg in ex['negatives']:
        alternative=t.encode(target(neg),add_special_tokens=False)+[t.eos_token_id]
        diff=divergence(ids,alternative)
        if not diff or diff in penalties:
            continue
        i,good_id,bad_id=diff
        head=m.get_output_embeddings().weight
        v=(head[good_id].float()-head[bad_id].float())*(1+norm.weight.float())
        values[i]+=v*(2*rms[0][i]/v.square().sum().clamp_min(1e-8))
        penalties.append(diff)
    return keys,values,roles,dict(loss=loss,contrasts=penalties,roles={k:roles.count(k) for k in TEACH})


def verify(d,stage,author):
    from pt_common import teacher_example
    results=scores(d,stage)
    programs={}
    for k,arms in results.items():
        if k not in DEV:
            raise ValueError('nondevelopment')
        ops=read(d/'calls'/(k+'-'+author+'.json'))['program']
        if arms[author]['program']!=ops:
            raise ValueError('teacher mismatch')
        if 'invalid' not in arms[author] and arms[author+'_flip']['program']!=flip(ops):
            raise ValueError('wrong mutation')
        pair=teacher_example(arms,author)
        if pair:
            programs[k]=dict(positive=ops,negatives=[pair['negative']],source=stage)
    return programs


def adjust(m,t,prompts,examples,gains,orig,parent,passes=2):
    if not examples:
        raise ValueError('no accepted programs')
    w=m.get_parameter(tensor(LAYER))
    if not torch.equal(parent,w):
        raise ValueError('wrong parent')
    history=[]
    try:
        for _ in range(passes):
            lines={k:records(m,t,prompts[k],ex) for k,ex in examples.items()}
            keys=torch.cat([v[0] for v in lines.values()])
            values=torch.cat([v[1] for v in lines.values()])
            scales=keys.new_tensor([gains[role] for line in lines.values() for role in line[2]])
            change=fit(keys,values*scales[:,None],ridge=.001)
            step,_=bounded(parent,w.float()-parent.float()+change)
            candidate,stats=bounded(orig,step.float()-orig.float())
            w.copy_(candidate)
            history.append(dict(rows={k:v[3] for k,v in lines.items()},**stats))
        return w.clone(),history
    finally:
        w.copy_(parent)


def guidance(examples,feedback,history):
    return ('You are updating Qwen itself to write numerical policy repair programs. '
       'The solver modifies its last MLP directly on all program tokens using correct teacher prefixes. '
       'At each first divergent token it also pushes away from measured inferior programs. '
       'Set the four positive strengths of this update by token type. One is neutral, larger is stronger. '
       'Control interference while improving both execution and retention. Return one JSON object only '
       'with numeric keys operation, tensor, number, syntax (each value from 0.25 to 2.0). '
       'Here are verified programs and their counterfactuals, simulator outcomes as [target,source] out of six, '
       'and previous updates. '+compact(dict(programs=examples,feedback=feedback,history=history)))


def evidence(rows):
    return {k:{a:dict(program=v['program'],scores=v.get('outcomes'),invalid=v.get('invalid'))
               for a,v in arms.items()} for k,arms in rows.items()}


def predict(d,m,t,name,prompts):
    return {k:local(m,t,p,d/'calls'/(k+'-'+name+'.json')) for k,p in prompts.items()}


@torch.inference_mode()
def first(d):
    prompts=read(d/'development.json')['prompts']
    examples=verify(d,'demo','demo')
    save(d/'examples1.json',examples)
    if not examples:
        raise ValueError('no verified demonstrations')
    feedback=dict(baseline=evidence(scores(d,'baseline')),teacher=evidence(scores(d,'demo')))
    gains=astra(guidance(examples,feedback,None),d/'calls'/'author1.json',True)
    if not gains:
        raise ValueError('invalid initial author')
    m,t=r.load_model()
    w=m.get_parameter(tensor(LAYER))
    orig=w.clone()
    child,history=adjust(m,t,prompts,examples,gains,orig,orig)
    save(d/'history1.json',history)
    write(d,'q1',orig,orig,child,gains)
    param,prior=r.apply(m,d/'q1.safetensors')
    if not torch.equal(param,child):
        raise ValueError('reload')
    answers=predict(d,m,t,'q1',prompts)
    param.copy_(prior)
    rows=batch(d,'review',{k:dict(original=[],q1=v) for k,v in answers.items()})
    print(evidence(rows),flush=True)


if __name__=='__main__':
    import sys
    first(Path(sys.argv[1]).resolve())
