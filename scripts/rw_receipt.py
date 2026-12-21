"""Collect compact, shareable pilot results after both independent rollout audits."""
import json
import sys
from pathlib import Path
from simrepair_edit import sha
import rw_protocol as rp


def read(p):
    return json.loads(p.read_text())


def receipt(d, transfer):
    report = read(d/'summary.json')
    order = read(d/'order-check.json')
    cross = read(transfer/'summary.json')
    freeze = read(d/'freeze.json')
    if not report['freeze']==order['freeze']==cross['freeze']==sha(d/'freeze.json'):
        raise ValueError('mismatched frozen editor')
    for k,h in freeze['hashes'].items():
        if sha(d/k)!=h:
            raise ValueError(k)
    if sha(transfer/'audit.json')!=cross['audit']:
        raise ValueError('transfer evidence')
    if read(d/'self.request.json')!=read(d/'parent.request.json') or read(d/'self.request.json')!=read(d/'teacher.request.json'):
        raise ValueError('different author request')
    if report['authors']['invalid']:
        raise ValueError('requires manual review of rejected calls')
    for a,p in freeze['arms'].items():
        if p and sha(d/p)!=cross['decisions'][a]['patch']:
            raise ValueError('transfer input')
    report['patches'] = {a:read(d/(a+'.json')) for a in freeze['arms'] if a!='base'}
    report['order'] = order
    report['design'] = read(d/'design.json')
    report['design']['fit_seconds'] = freeze['seconds']
    report['author_calls'] = {a:read(d/(a+'.reply.json')) for a in ('q1','self','parent','teacher','blind')}
    report['diagnostics'] = {}
    for a in ('q1','self'):
        prompt = read(d/(a+'.request.json'))['prompt']
        report['diagnostics'][a] = json.loads(prompt.split('No tools. ')[1])
    report['transfer_audit'] = cross['audit']
    for panel in ('gate','probe'):
        f = d/panel
        table = report[panel]['table']
        if sha(f/'evaluation/report.json')!=report[panel]['evidence'] or any(v['valid']!=4 for v in table.values()):
            raise ValueError('incomplete panel')
        dec = read(f/'decisions.json')
        if dec['reverted']!=dec['rows']['base']:
            raise ValueError('revert mismatch')
        report[panel]['calls'] = dec['rows']
        raw = read(f/'evaluation/report.json')['arms']
        for arm,entry in table.items():
            cases = {k:[v['target'],v['source']] for k,v in raw[arm].items() if not k.endswith('4')}
            entry['shifted_pairs'] = cases
            entry['sum_case_minima'] = sum(min(vals) for vals in cases.values())
    return report


if __name__=='__main__':
    result = receipt(*map(Path,sys.argv[1:3]))
    with Path(sys.argv[3]).open('x') as f:
        json.dump(result,f,indent=2,allow_nan=False)
