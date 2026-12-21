"""Native Qwen3.5-0.8B GSM8K solver. Never log generated text."""
from pathlib import Path
import hashlib,json,re,random,os
import torch
from transformers import AutoModelForImageTextToText,AutoTokenizer
ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data/selfwsp'
MODEL=DATA/'model'
def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
def save(path,value):
    with path.open('x') as f:
        json.dump(value,f,indent=2,allow_nan=False)

def load():
    if sha(next(MODEL.glob('*.safetensors')))!='04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696':
        raise ValueError('bad weights')
    model=AutoModelForImageTextToText.from_pretrained(MODEL,dtype=torch.bfloat16,local_files_only=True).to('cuda').eval()
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True,padding_side='left')
    return model,tok

def questions(dataset='gsm8k'):
    if dataset=='math':
        if (sha(DATA/'math_train.jsonl')!='abe7982b4d8c98394fe185fb152568a2c784a4157a75fe42b9c01857e71f0c6e'
            or sha(DATA/'math500.jsonl')!='35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132'):
            raise ValueError('MATH inputs changed')
        seen={''.join(json.loads(x)['problem'].split()) for x in (DATA/'math500.jsonl').read_text().splitlines()}
        rows=[]
        for line in (DATA/'math_train.jsonl').read_text().splitlines():
            x=json.loads(line)
            key=''.join(x['problem'].split())
            if key not in seen: rows.append(dict(question=x['problem'],answer=x['answer'],math=True))
            seen.add(key)
        if len(rows)!=7273: raise ValueError('MATH split')
        random.Random(11).shuffle(rows)
        return rows
    if dataset!='gsm8k': raise ValueError(dataset)
    if sha(DATA/'train.jsonl')!='17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465':
        raise ValueError('bad GSM8K train')
    rows=[json.loads(l) for l in (DATA/'train.jsonl').read_text().splitlines()]
    random.Random(11).shuffle(rows)
    return rows

class Presence:
    def __init__(self,n): self.n=n
    def __call__(self,input_ids,scores):
        ids=input_ids[:,self.n:]
        scores.scatter_(1,ids,scores.gather(1,ids)-1.5)
        return scores

def math_answer(text):
    final=text.partition('</think>')[2]
    content=final.rpartition(r'\boxed{')[2]
    if content==final: return None
    level=1
    for i,c in enumerate(content):
        level+=(c=='{')-(c=='}')
        if level==0: return ''.join(content[:i].split())
    return None

def answer(text):
    if '</think>' not in text: return None
    text=text.rsplit('</think>',1)[1].replace(',','')
    from fractions import Fraction
    boxed=math_answer('</think>'+text)
    if r'\boxed{' in text:
        if boxed is None: return None
        token=boxed
    else:
        matches=re.findall(r'\\(?:d|t)?frac\{[+-]?[0-9]+\}\{[+-]?[0-9]+\}|[+-]?[0-9]+(?:\.[0-9]+)?(?:\s*/\s*[+-]?[0-9]+)?',text)
        if not matches: return None
        token=matches[-1].replace(' ','')
    latex=re.fullmatch(r'\\(?:d|t)?frac\{([+-]?[0-9]+)\}\{([+-]?[0-9]+)\}',token)
    if latex: token='/'.join(latex.groups())
    if len(token)>100 or not re.fullmatch(r'[+-]?[0-9]+(?:\.[0-9]+|/[+-]?[0-9]+)?',token): return None
    try:
        n=Fraction(*map(int,token.split('/'))) if '/' in token else Fraction(token)
    except (ValueError, ZeroDivisionError):
        return None
    return str(n.numerator) if n.denominator==1 else None

@torch.inference_mode()
def solve(model,tok,rows,seed,limit,batch):
    samples=[]
    torch.manual_seed(seed)
    for i in range(0,len(rows),batch):
        group=rows[i:i+batch]
        texts=[tok.apply_chat_template([dict(role='user',content=r['question']+' Give your final answer inside \\boxed{}.')],
             tokenize=False,add_generation_prompt=True,enable_thinking=True) for r in group]
        x=tok(texts,padding=True,return_tensors='pt').to('cuda')
        n=x.input_ids.shape[1]
        y=model.generate(**x,max_new_tokens=limit,do_sample=True,temperature=.6,top_p=.95,top_k=20,
                logits_processor=[Presence(n)],pad_token_id=tok.pad_token_id)[:,n:]
        for r,ids in zip(group,y.tolist(),strict=True):
            ids=[k for k in ids if k!=tok.pad_token_id]
            text=tok.decode(ids,skip_special_tokens=True)
            if r.get('math'):
                val=math_answer(text)
                truth=''.join(r['answer'].split())
            else:
                val=answer(text)
                truth=r['answer'].split('#### ')[-1].replace(',','').strip()
            samples.append(dict(correct=val==truth,prediction=val,length=len(ids),
                unfinished='</think>' not in text,repeat=1-len(set(zip(ids,ids[1:],ids[2:])))/max(1,len(ids)-2)))
    return samples

if __name__=='__main__':
    import sys
    d=Path(sys.argv[1])
    d.mkdir(exist_ok=False)
    settings=dict(seed=11,batch=8,limit=512,per_gate=4,validation=8,solver=sha(Path(__file__)))
    save(d/'pilot.json',settings)
    m,t=load()
    rows=questions()
    for phase,group in [('practice',rows[:8]),('validation',rows[-8:])]:
        result=solve(m,t,group,11,512,8)
        save(d/(phase+'.json'),result)
        print(phase,sum(r['correct'] for r in result),flush=True)
