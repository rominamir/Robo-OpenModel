"""Bounded grammar and numerical operations inspired by Self-WSP Appendix A."""
import json,math,random
import torch

OPS=['zero','scale','normal','add','fill','project','expression']
EXPRESSIONS=['-S','S - np.mean(S)','S / (np.std(S) + 1e-6)','np.mean(X)','np.mean(B)']
PREFIX='model.language_model.layers.'
def tensors(m):
    result={k[len(PREFIX):]:v for k,v in m.named_parameters() if k.startswith(PREFIX)}
    if len(result)!=318: raise ValueError(len(result))
    return result

def unit(shape,layout):
    if layout=='flat': return math.prod(shape)
    if len(shape)!=2 or layout not in ('rows','columns'): raise ValueError('layout')
    return shape[0 if layout=='rows' else 1]

def valid(x): return type(x) in (int,float) and -10<=x<=10

def replacement(x,original,e,generator):
    layout=e['layout']
    a,n,v=e['start'],e['count'],e['value']
    size=unit(x.shape,layout)
    if not valid(v) or type(a)!=int or type(n)!=int or not 0<=a<size or not 1<=n<=size:
        raise ValueError('invalid range')
    view=x.flatten() if layout=='flat' else x if layout=='rows' else x.T
    idx=(torch.arange(n,device=x.device)+a)%size
    s=view[idx]
    op=e['operation']
    if op=='scale': out=s*v
    elif op=='zero': out=torch.zeros_like(s)
    elif op=='normal': out=torch.randn(s.shape,device=s.device,generator=generator)*abs(v)*x.std(correction=0)+x.mean()
    elif op=='fill': out=torch.full_like(s,v)
    elif op=='add': out=s+v
    elif op=='project':
        j=e['direction']
        if layout!='columns' or type(j)!=int or not 0<=j<x.shape[1]: raise ValueError('direction')
        d=torch.nn.functional.normalize(x[:,j],dim=0)
        out=s-v*torch.outer(s@d,d)
    elif op=='expression':
        out=[lambda:-s,lambda:s-s.mean(),lambda:s/(s.std(correction=0)+1e-6),
             lambda:x.mean(),lambda:original.float().mean()][EXPRESSIONS.index(e['expression'])]()
    else: raise ValueError('operation')
    view[idx]=out
    return x

@torch.no_grad()
def patch(params,original,edits,seed):
    if not 1<=len(edits)<=2: raise ValueError('arity')
    before={}
    after={}
    generator=torch.Generator(device=next(iter(params.values())).device).manual_seed(seed)
    for e in edits:
        k=e['tensor']
        p=params[k]
        if k not in before: before[k]=p.detach().clone()
        y=replacement(after.get(k,p).float().clone(),original[k],e,generator).bfloat16()
        if not torch.isfinite(y).all(): raise ValueError('nonfinite')
        prev=after.get(k,p)
        if torch.equal(y,prev): raise ValueError('no change')
        if e['count']==unit(p.shape,e['layout']):
            if e['operation'] in ('scale','zero'): raise ValueError('uniform rescale')
            j=prev.abs().argmax()
            scale=y.flatten()[j].float()/prev.flatten()[j].float()
            if torch.equal((prev.float()*scale).bfloat16(),y): raise ValueError('uniform rescale')
        after[k]=y
    delta=sum(int(torch.count_nonzero(after.get(k,params[k])!=v)) for k,v in original.items()
              if k in after or not torch.equal(params[k],v))
    if delta>8000000 or all(torch.equal(before[k],after[k]) for k in before): raise ValueError('displacement')
    restore(params,after)
    return before,delta

@torch.no_grad()
def restore(params,snapshot):
    for k,x in snapshot.items(): params[k].copy_(x)

def random_edit(params,r):
    k=r.choice(list(params))
    x=params[k]
    layout=r.choice(['flat','rows','columns']) if x.ndim==2 else 'flat'
    size=unit(x.shape,layout)
    n=r.choice([1,4,16,64,256,1024,4096,16384,65536,131072]) if r.random()<.5 else round(2**r.uniform(0,17))
    op=r.choice(OPS[:6 if layout=='columns' else 5])
    v={'zero':0,'scale':r.choice([0,.2,.5,1,2,3,-1]),'normal':r.choice([.2,.5,1,2,3]),
       'project':r.choice([.2,.5,1,1.5,2,3])}.get(op,r.choice([-1,1])*10**r.uniform(-3,0))
    return dict(tensor=k,layout=layout,start=r.randrange(size),count=min(size,n),operation=op,value=v,
                direction=r.randrange(size) if op=='project' else 0)

def schema(**props):
    return dict(type='object',properties=props,required=list(props),additionalProperties=False)

def array(item):
    return dict(type='array',items=item,minItems=1,maxItems=2)

def describe(x):
    z=x.float()
    idx=torch.linspace(0,z.numel()-1,min(z.numel(),64),device=z.device).long()
    def norms(axis):
        y=z.norm(dim=axis)
        return [round(v,5) for v in y[torch.linspace(0,len(y)-1,min(64,len(y))).long()].tolist()]
    return dict(shape=list(x.shape),mean=z.mean().item(),std=z.std(correction=0).item(),
                samples=list(zip(idx.tolist(),z.flatten()[idx].tolist())),
                row_norms=norms(1) if x.ndim==2 else [],column_norms=norms(0) if x.ndim==2 else [])

class Editor:
    def __init__(self,m,t,p,seed,ordered):
        import xgrammar as xgr
        self.m,self.t,self.p,self.ordered=m,t,p,ordered
        ids=[f'p{i}' for i in range(len(p))]
        r=random.Random(seed)
        r.shuffle(ids)
        self.mapping=dict(zip(ids,sorted(p)))
        self.catalog=[dict(id=i,name='layers.'+k,shape=list(p[k].shape)) for i,k in self.mapping.items()]
        if ordered:
            self.catalog.sort(key=lambda item:(int(item['name'].split('.')[1]),item['name']))
        else: r.shuffle(self.catalog)
        self.compiler=xgr.GrammarCompiler(xgr.TokenizerInfo.from_huggingface(t,vocab_size=m.config.text_config.vocab_size))
    def call(self,messages,request,grammar):
        from xgrammar.contrib.hf import LogitsProcessor
        messages.append(dict(role='user',content=request+' Respond with JSON matching '+json.dumps(grammar)))
        text=self.t.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
        x=self.t(text,return_tensors='pt').to('cuda')
        n=x.input_ids.shape[1]
        if n>32000: raise ValueError('context')
        guide=LogitsProcessor(self.compiler.compile_json_schema(json.dumps(grammar)))
        y=self.m.generate(**x,max_new_tokens=256,do_sample=True,temperature=.7,top_p=.95,top_k=20,
                          logits_processor=[guide],pad_token_id=self.t.pad_token_id)
        response=self.t.decode(y[0,n:],skip_special_tokens=True)
        messages.append(dict(role='assistant',content=response))
        return json.loads(response)
    @torch.inference_mode()
    def propose(self,feedback,seed):
        torch.manual_seed(seed)
        prompt="""You are Qwen3.5-0.8B. Improve the target Qwen model on mathematics by changing decoder weights directly.
Do not force thinking to end prematurely. Use practice results only. Select one or two tensors for inspection.
Then design a patch on one or two consecutive slices with wraparound. Valid values are -10 to 10. Counts are positive.
normal redraws with tensor mean and absolute value times std. project subtracts the scaled projection along a named column.
Expressions use a fixed whitelist. Whole tensor scaling and changes above 8 million BF16 values are forbidden.
Accepted edits change the target solver. Neither batch may regress. Required total gain is """+str(3 if self.ordered else 1)
        choices=self.mapping
        messages=[dict(role='system',content=prompt+' Catalog '+json.dumps(self.catalog,separators=(',',':')))]
        request='Practice '+json.dumps(feedback)
        if self.ordered:
            layer=self.call(messages,request+' Select layer.',schema(stop=dict(const=False),layer=dict(enum=list(range(24)))))['layer']
            choices={i:k for i,k in choices.items() if k.startswith(str(layer)+'.')}
            request='Layer tensors '+json.dumps(choices)
        chosen=self.call(messages,request+' Choose tensors to inspect.',schema(tensors=array(dict(enum=list(choices)))))['tensors']
        specs=[]
        stats={}
        for i in dict.fromkeys(chosen):
            x=self.p[choices[i]]
            stats[i]=describe(x)
            for layout in (['flat','rows','columns'] if x.ndim==2 else ['flat']):
                size=unit(x.shape,layout)
                specs.append(schema(tensor=dict(const=i),layout=dict(const=layout),
                    start=dict(type='integer',minimum=0,maximum=size-1),count=dict(type='integer',minimum=1,maximum=size),
                    operation=dict(enum=[o for o in OPS if o!='project' or layout=='columns']),
                    value=dict(type='number'),direction=dict(type='integer',minimum=0,maximum=size-1),
                    expression=dict(enum=EXPRESSIONS)))
        obj=self.call(messages,json.dumps(stats)+' Propose edits.',schema(action=dict(const='edit'),edits=array(dict(anyOf=specs))))
        return [dict(e,tensor=choices[e['tensor']]) for e in obj['edits']]
