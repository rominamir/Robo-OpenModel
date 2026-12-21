"""Run the constrained development protocol in a fresh directory after asset preparation."""
import argparse,os,subprocess,json,time
from pathlib import Path
root=Path(__file__).resolve().parents[1]
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    a=p.parse_args()
    dest=a.output.resolve()
    dest.mkdir(exist_ok=False)
    env=dict(os.environ,ALTER_PILOT_OUTPUT=str(dest/'editors'),CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='6')
    def run(name,venv,script,*args):
        cmd=[str(root/venv/'bin/python'),str(root/'scripts'/script),*map(str,args)]
        start=time.monotonic()
        with (dest/f'{name}.log').open('x') as log:
            r=subprocess.run(cmd,cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT)
        with (dest/'ledger.jsonl').open('a') as f:
            print(json.dumps(dict(stage=name,argv=cmd,seconds=time.monotonic()-start,code=r.returncode)),file=f)
        r.check_returncode()
    for stage in ('init','astra','base','patch','direct'):
        run(stage,'.venv-train','alter_editor_pilot.py',stage)
    run('compile','.venv-alter','alter_paired.py',root/'data/alter/runtime/adapters/ss0/lora_s1000',dest/'compiled')
    run('practice','.venv-sim','alter_execute.py',dest/'compiled',dest/'practice','--include-controls')
    run('audit','.venv-sim','alter_audit_run.py',dest/'audit.json',*[dest/'practice'/key for key in ['v044','S','published','astra','base','direct']])
if __name__=='__main__':main()
