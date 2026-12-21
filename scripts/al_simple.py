"""Simple selector syntax for tensor inspection. Retain the forced-program format."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch
import torch
import al_active as active
from al_active import r
import al_receipt

SIM = Path(__file__).with_name('al_simple_sim.py')
READ = ('Inspect one policy tensor slice of up to 256 values. Output exactly one plain-text '
        'selector on one line. Do not include quotes, a JSON object, markdown or explanations. '
        'An invalid request consumes your inspection, but you may still submit a patch.')
old_parse = active.parse
old_design = active.design


def parse(raw,reading):
    if reading:
        selector = raw.strip()
        return [selector] if r.tensor.ACCESS.fullmatch(selector) else None
    return old_parse(raw,False)


def design():
    spec = old_design()
    spec['scope'] = 'mandatory edit with single literal optional read, fresh seeds +800'
    spec['files'].update(al_simple=r.sha(Path(__file__)),al_simple_sim=r.sha(SIM))
    return spec


def compile_nonzero(weights,program):
    out,stats = active.compile_original(weights,program)
    if not stats['changed']:
        raise ValueError('unchanged')
    return out,stats


@contextmanager
def simple():
    with patch.multiple(active,READ=READ,SIM=SIM,parse=parse,design=design,propose=active.original_propose), \
            active.active(), patch.object(r.tensor,'compile_patch',compile_nonzero):
        yield


@torch.inference_mode()
def replay(source,out):
    # Classify format errors on the original Q0 inspection calls only.
    m,t = r.load_model()
    report = {}
    for case in r.CASES:
        f = source/case/'base'
        text = r.read(f/'inspect-prompt.json')['text']
        inp = t(r.wrap(t,text),return_tensors='pt').to('cuda')
        y = m.generate(**inp,do_sample=False,max_new_tokens=160)[0,inp.input_ids.shape[1]:]
        raw = t.decode(y,skip_special_tokens=True)
        orig = r.read(f/'inspect.json')
        if len(y)!=orig['output_tokens'] or old_parse(raw,True)!=orig['program']:
            raise ValueError('replay disagreement')
        try:
            obj=r.json.loads(raw)
            fields = sorted(obj.keys()) if isinstance(obj,dict) else type(obj).__name__
        except ValueError:
            fields='invalid JSON'
        report[case] = dict(tokens=len(y),structure=fields,parsed=orig['program'])
    r.save(out,report)


if __name__=='__main__':
    d=Path(sys.argv[1]).resolve()
    if sys.argv[2]=='run':
        with simple():
            r.run(d)
    elif sys.argv[2]=='audit':
        with simple():
            report=al_receipt.audit(d,False,SIM)
        for k in r.CASES:
            for name,row in report['cases'][k]['calls'].items():
                for stage in ('first','second'):
                    if row[stage]['state'].get('changed')==0:
                        raise ValueError('unchanged')
        r.save(Path(sys.argv[3]),report)
    elif sys.argv[2]=='replay':
        replay(d,Path(sys.argv[3]))
    else:
        raise ValueError('stage')
