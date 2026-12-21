"""Post hoc active-intervention diagnostic. Keep the original autonomous trace immutable."""
from contextlib import contextmanager, ExitStack
import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch
import al_run as r

READ = ('Before programming, request a mandatory tensor inspection. Request 1 to 4 selectors, '
        'at most 256 numbers each. Return exactly one JSON object with keys first_read '
        '(one selector string) and additional (array of zero to three further selector strings). '
        'Your requested values will be supplied next.')
WRITE = (r.WRITE.replace('Return only a JSON array of up to 12 sequential instructions.',
         'You must propose a nonzero candidate for a simulator trial, even if unsure. '
         'Return only a JSON object with keys first_op (one instruction array) and additional '
         '(array of zero to eleven further instructions).')
         .replace('Empty array means unchanged.','Both fields are required. A no-op fails validation.'))
SIM = Path(__file__).with_name('al_active_sim.py')
original_design = r.design
compile_original = r.tensor.compile_patch


def parse(raw, reading):
    def unique(items):
        if len(dict(items))!=len(items):
            raise ValueError('duplicate')
        return dict(items)
    if len(raw)>8000:
        return None
    try:
        obj = json.loads(raw,object_pairs_hook=unique)
        json.dumps(obj,allow_nan=False)
    except (ValueError,RecursionError):
        return None
    key = 'first_read' if reading else 'first_op'
    if type(obj)!=dict or set(obj)!={key,'additional'} or type(obj['additional'])!=list:
        return None
    return [obj[key],*obj['additional']]


def design():
    spec = original_design()
    spec['files'].update(al_active=r.sha(Path(__file__)),al_active_sim=r.sha(SIM))
    spec['scope']='exploratory forced-proposal, new seeds +400, both nonempty reads and real changes required'
    return spec


def run_batch(d,name,policies):
    b = d/name
    b.mkdir()
    (b/'split.txt').write_text('test' if name=='test' else 'practice')
    r.save(b/'inputs.json',{case:{a:os.path.relpath(p,b) for a,p in row.items()} for case,row in policies.items()})
    with (b/'sim.log').open('x') as log:
        subprocess.run([r.CPU,SIM,b],check=True,timeout=600,stdout=log,stderr=log)
    return r.read(b/'report.json')


def propose(d,case,arm,stage,m,t,original,baseline,prior):
    folder = d/case/arm
    def validate(weights,program):
        if 'error' in r.read(folder/'slices.json'):
            raise ValueError('invalid inspection')
        out,stats = compile_original(weights,program)
        if not stats['changed']:
            raise ValueError('unchanged')
        return out,stats
    with patch.object(r.tensor,'compile_patch',validate):
        return original_propose(d,case,arm,stage,m,t,original,baseline,prior)


original_propose = r.propose


@contextmanager
def active():
    # Scope changes to this independent experiment. Original files remain hash-bound.
    with ExitStack() as stack:
        for key,value in dict(READ=READ,WRITE=WRITE,design=design,run_batch=run_batch,propose=propose).items():
            stack.enter_context(patch.object(r,key,value))
        stack.enter_context(patch.object(r.tensor,'parse',parse))
        yield


if __name__=='__main__':
    with active():
        r.run(Path(sys.argv[1]).resolve())
