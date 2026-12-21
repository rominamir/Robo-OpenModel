"""Run fixed, matched development episodes. All outputs are practice-only."""
import sys, argparse, hashlib, json, subprocess, time
from pathlib import Path
root=Path(__file__).resolve().parents[1]
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('compiled',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--reuse',type=Path)
    parser.add_argument('--include-controls',action='store_true')
    args=parser.parse_args()
    compiled=args.compiled.resolve()
    out=args.out.resolve()
    info=json.loads((compiled/'compiled.json').read_text())
    if set(info['arms'])!={'astra','base','direct'}:raise ValueError('incomplete registration')
    if sha(root/'data/alter/runtime/adapters/ss0/lora_s1000/adapter_model.safetensors')!=info['source']:raise ValueError('source mismatch')
    jobs={k:compiled/k for k in ['astra','base','direct']}
    if args.include_controls:
        src=root/'data/alter/runtime/adapters/ss0'
        jobs={'v044':None,'S':src/'lora_s1000','published':src/'edits/agent/session_s0.5',**jobs}
    script=root/'scripts/alter_rollout.py'
    out.mkdir(parents=True,exist_ok=False)
    plan=json.loads((root/'data/alter/release/plans/ss0_practice.json').read_text())
    ids=[next(e['episode_id'] for e in plan['episodes'] if e['tier']==t and e['split']=='practice') for t in ('new','a','anchor')]
    if info['ids']!=ids:raise ValueError('practice plan drift')
    result={'scope':'adapted one-shot practice only','episodes':ids,'driver':sha(script),'arms':{}}
    for name,path in jobs.items():
        expected=sha(path/'adapter_model.safetensors') if path else None
        if name in info['arms'] and expected!=info['arms'][name]['sha256']:raise ValueError('adapter changed')
        if sha(script)!=result['driver']:raise RuntimeError('driver changed')
        argv=[sys.executable,str(script),'--arm',name,'--output',str(out/name)]
        if path:argv+=['--adapter',str(path)]
        for eid in ids:argv+=['--episode-id',eid]
        start=time.monotonic()
        source=out/name
        if args.reuse and (args.reuse/name/'receipt.json').exists():
            source=(args.reuse/name).resolve()
        else:
            with (out/(name+'.log')).open('x') as log:
                subprocess.run(argv,cwd=root,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=1200)
        receipt=json.loads((source/'receipt.json').read_text())
        if receipt['arm']!=name or receipt['script_sha256']!=result['driver'] or result.setdefault('plan',receipt['plan_sha256'])!=receipt['plan_sha256']:raise ValueError('trial mismatch')
        rows=receipt['episodes']
        if sorted(r['episode_id'] for r in rows)!=sorted(ids) or any(type(r['success']) not in (int,bool) or r['success'] not in (0,1) or (path and r['adapter_sha256']!=expected) for r in rows):raise ValueError('coverage or identity mismatch')
        result['arms'][name]=dict(adapter=expected,receipt=str(source/'receipt.json'),seconds=time.monotonic()-start if source==out/name else None,success={r['episode_id']:r['success'] for r in rows})
        print(name,result['arms'][name],flush=True)
    (out/'comparison.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':main()
