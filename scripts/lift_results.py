"""Compute per-shift results from the frozen simulator report without pooling nominal controls."""
import json
import sys
from pathlib import Path
from lift_editor import sha, read, save


def summarize(d):
    report=read(d/'evaluated/report.json')
    lock=read(d/'evaluated/lock.json')
    if (report['split']!='transfer' or lock['inputs']!=sha(d/'programs.json') or
        report['lock']!=sha(d/'evaluated/lock.json') or
        read(d/'programs.json')!={**read(d/'transfer-programs.json'),**read(d/'reference/programs.json')}):
        raise ValueError('program drift')
    trials=read(d/'transfer.json')['outputs']
    replay=read(d/'recheck.json')
    if replay['transfer']!=sha(d/'transfer.json'):
        raise ValueError('replay run mismatch')
    summary={}
    for arm,cases in report['arms'].items():
        if set(cases)!={'t1','t2','t3','t4'}:
            raise ValueError('incomplete cases')
        shifted=[cases[k] for k in ('t1','t2','t3') if cases[k] is not None]
        summary[arm]=dict(target=[cases[k]['target'] if cases[k] else None for k in ('t1','t2','t3')],
                          total=sum(r['target'] for r in shifted),valid=len(shifted),
                          source=sum(r['source'] for r in shifted),
                          null_target=cases['t4']['target'] if cases['t4'] else None)
        if arm in replay['checks']:
            expected='target-source' if arm.endswith('_minus') else 'source-target'
            for role in ('replay','reordered'):
                summary[arm][role]=sum(replay['checks'][arm][k][role]==expected for k in ('t1','t2','t3'))
        for case,r in cases.items():
            if (r is None)!=(lock['programs'][arm][case] is None):
                raise ValueError('missing program')
            if r is not None:
                for role in ('source','target'):
                    if sum(r['successes'][role])!=r[role] or len(r['successes'][role])!=report['n']:
                        raise ValueError('success count')
    return dict(scores=summary,episodes=report['episodes'],decisions=trials,astra=read(d/'reference/programs.json'),
          patches={k:read(d/(k+'.json')) for k in [*read(d/'freeze.json')['edits'],'dual','iterated']},
          hashes={p:sha(d/p) for p in ('verified/report.json','evaluated/report.json','freeze.json',
                            'contrast-lock.json','transfer-lock.json','recheck.json','programs.json')})


if __name__=='__main__':
    result=summarize(Path(sys.argv[1]))
    save(Path(sys.argv[2]),result)
    for key,item in result['scores'].items():
        print(key,item)
