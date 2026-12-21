"""Reconstruct programs, verify matched inputs and weights and collect audit summaries."""
from pathlib import Path
import sys
import json
from tempfile import TemporaryDirectory
import autoalter as a


def check(d):
    report=a.read(d/'summary.json')
    if report['design']!=a.design() or set(a.IDS['dev'])&set(a.IDS['probe']):
        raise ValueError('design')
    if any(a.digest(Path(__file__).with_name(k))!=v for k,v in report['audit_runner'].items()):
        raise ValueError('audit source mismatch')
    source=a.source()
    report['self_check']=a.digest(Path(__file__))
    frozen=a.read(a.SOURCE/'freeze.json')
    report['checkpoint_digests']={k:(frozen['hashes'][v] if v else a.ed.ANCHOR)
                                  for k,v in report['design']['checkpoints'].items()}
    refs={}
    report['episodes']=0
    for stage,panel in report['panels'].items():
        f=d/stage
        if (a.verify(d,stage)!=panel['rows'] or panel['plan']!=a.read(f/'plan.json')
                or panel['audit']!=a.digest(f/'audit.json')):
            raise ValueError(stage)
        calls={n:a.read(f/(n+'.json')) for n in (*a.NAMES,'astra')}
        prompts=a.read(f/'prompts.json')
        for arm,call in calls.items():
            if call['program']!=panel['rows'][arm]['program']:
                raise ValueError(arm)
            expected=a.context(source)
            if stage=='probe':
                prev=report['panels']['dev']['rows']
                expected+=(' Update your program after paired simulator feedback on two practice scenes. '
                           'Return the full replacement program from original S. Invalid initial programs used S as fallback. '
                           +json.dumps({k:prev[k] for k in ('original',arm)}))
            if prompts[arm]!=expected:
                raise ValueError('feedback mismatch')
        panel['calls']=calls
        panel['invalid']=[n for n,c in calls.items() if c['program'] is None]
        for arm,row in panel['rows'].items():
            with TemporaryDirectory() as tmp:
                metrics=a.compile_arm(source,row['program'] or [],Path(tmp)/'candidate',arm=='random')
                if metrics!=panel['plan']['metrics'][arm]:
                    raise ValueError('reconstruction')
            key=panel['plan']['reps'][arm]
            adapter=f/(arm+'.adapter')
            files={p.name:a.digest(p) for p in adapter.iterdir() if p.name!='wsp_edit.json'}
            if files!=refs.setdefault((stage,key),files):
                raise ValueError('duplicate configs')
        panel['runs']={}
        audit=a.read(f/'audit.json')
        for n in panel['plan']['adapters']:
            folder=f/n/'eval'/n/'practice'
            records=folder/'episodes.jsonl'
            item=audit['arms'][n]
            meta=a.read(folder/'arm.json')
            if (meta['base_sha256']!='877b3ec1130548b69af7f8aeef3ec9d3fc7738040f0b9beb490857ec970997ae'
                    or meta['fake'] or meta['adapter_sha256']!=item['adapter'] or
                    a.digest(records)!=item['records_sha256'] or
                    [a for a in item['results'] if a not in panel['plan']['ids'][stage]]):
                raise ValueError('episode drift')
            panel['runs'][n]=dict(base=meta['base_sha256'],records=item['records_sha256'],
                                  results=item['results'],arm=a.digest(folder/'arm.json'))
            report['episodes']+=len(item['results'])
    return report


if __name__=='__main__':
    a.save(Path(sys.argv[2]),check(Path(sys.argv[1])))
