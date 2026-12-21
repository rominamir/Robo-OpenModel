"""Only native simulator records can supply development feedback."""
import json
import subprocess
from recursive_panel import ROOT,simulate
from recursive_inference import save

def read(path):
    return json.loads(path.read_text())

def evaluate(d,name):
    program=read(d/(name+'.json'))['program']
    if not program:
        save(d/(name+'.invalid.json'),dict(rejected='invalid inner action'))
        return
    source=d/(name+'.program.json')
    adapter=d/(name+'.adapter')
    save(source,program)
    with (d/(name+'.compile.log')).open('x') as f:
        subprocess.run([ROOT/'.venv-alter/bin/python',ROOT/'scripts/recursive_robot.py',adapter,source],
                       cwd=ROOT,check=True,timeout=180,stdout=f,stderr=f)
    simulate(d,name,adapter)

def audit(d,tag,names):
    report=d/(tag+'.audit.json')
    with (d/(tag+'.audit.log')).open('x') as f:
        subprocess.run([ROOT/'.venv-sim/bin/python',ROOT/'scripts/recursive_audit.py',report,
                       *(d/name for name in names)],check=True,timeout=300,stdout=f,stderr=f)
    return read(report)['arms']
