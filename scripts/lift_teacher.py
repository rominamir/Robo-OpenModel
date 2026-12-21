"""Bounded one-shot independent Astra calls for Lift repair. No rollout or test feedback."""
import sys
import json
from pathlib import Path
from simrepair_edit import ROOT,parse,sha
from recursive_inference import astra, save
import recursive_inference as engine

def run(cases,d,role):
    if role not in ('dev','transfer'):
        raise ValueError(role)
    engine.parse=parse
    d.mkdir(exist_ok=False)
    data=[r for r in json.loads(cases.read_text()) if r['split']==role]
    if len(data)!=4:
        raise ValueError('case count')
    save(d/'design.json',dict(inputs=sha(cases),role=role,requests=4,code={p.name:sha(p) for p in
          [Path(__file__),ROOT/'scripts/recursive_inference.py',ROOT/'scripts/simrepair_edit.py',
           ROOT/'scripts/alter_editor_pilot.py']}))
    result={}
    for row in data:
        name=row['id']
        result[name]=astra(row['prompt'],d/(name+'.json'),False)
    save(d/'programs.json',{'astra':result})

if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
