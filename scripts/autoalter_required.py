"""Separate forced nonzero diagnostic. Keep prior study and scripts immutable."""
from pathlib import Path
from unittest.mock import patch
import json,sys,subprocess
import autoalter as a
import autoalter_receipt as receipt

ORIGINAL=a.parse
COMPILE=a.compile_arm
DESIGN=a.design
CONTEXT=a.context
SIM=Path(__file__).with_name('autoalter_run.py')


def mandatory(raw,outer=False):
    def unique(items):
        if len(items)!=len(dict(items)):
            raise ValueError('duplicate')
        return dict(items)
    try:
        x=json.loads(raw,object_pairs_hook=unique)
    except (ValueError, RecursionError):
        return None
    if type(x)!=dict or set(x)!={'first_op','additional'} or type(x['additional'])!=list:
        return None
    ops=ORIGINAL(json.dumps([x['first_op'],*x['additional']]))
    if ops and any(abs(op[-1]-1)>=1e-6 for op in ops):
        return ops
    return None


def instruction(x):
    prompt=CONTEXT(x)
    return prompt.replace('a JSON array of at most eight instructions',
        'a JSON object with fields "first_op" containing one instruction and "additional" containing '
        'a JSON array of zero to seven further instructions. Each instruction is').replace(
        'Empty array keeps S.', 'For this diagnostic you must submit a nonzero intervention for simulation. '
        'At least one gain must differ from 1 by at least 0.000001 and change stored parameters.')


def compile_verified(x,ops,d,shuffle):
    with patch.object(a,'parse',ORIGINAL):
        row=COMPILE(x,ops,d,shuffle)
    if ops and not (row['changed']>0 and row['l2']>0):
        raise ValueError('program rounded away')
    return row


def design():
    spec=DESIGN()
    files=['autoalter_audit','autoalter_run','autoalter_required','autoalter_receipt']
    spec['code'].update({k:a.digest(Path(__file__).with_name(k+'.py')) for k in files})
    spec['scope']='mandatory nonzero diagnostic reusing both practice cohorts, fallback S never counted as valid'
    return spec


def main(d,stage):
    if stage in ('dev','probe'):
        a.run(d,stage)
        return
    if stage!='fresh':
        raise ValueError(stage)
    for panel in ('dev','probe'):
        subprocess.run([sys.executable,__file__,d,panel],check=True)
        subprocess.run([a.ROOT/'.venv-sim/bin/python',SIM,d,panel],check=True)
        print(a.verify(d,panel),flush=True)
    if a.read(d/'design.json')!=design():
        raise ValueError('drift')
    a.save(d/'summary.json',dict(design=design(),audit_runner={},mode=stage,
        panels={s:dict(rows=a.verify(d,s),plan=a.read(d/s/'plan.json'),
                audit=a.digest(d/s/'audit.json')) for s in ('dev','probe')}))
    report=receipt.check(d)
    for panel in report['panels'].values():
        valid={}
        for k,item in panel['rows'].items():
            if item['program'] is None:
                continue
            if k!='original':
                ops=item['program']
                if (not ops or mandatory(json.dumps(dict(first_op=ops[0],additional=ops[1:])))!=ops
                    or panel['plan']['metrics'][k]['changed']<=0):
                    raise ValueError('zero edit')
            valid[k]=[item['new'],item['prior_spatial']]
        panel['valid_scores']=valid
        panel['fallback_including_random']=[k for k in panel['rows'] if k not in valid]
    a.save(d/'receipt.json',report)


if __name__=='__main__':
    with patch.object(a,'context',instruction), patch.object(a,'parse',mandatory), \
            patch.object(a,'compile_arm',compile_verified), patch.object(a,'design',design):
        main(Path(sys.argv[1]).resolve(),sys.argv[2])
