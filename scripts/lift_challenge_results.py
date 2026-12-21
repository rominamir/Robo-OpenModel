"""Inspect independent shift cases, grouping by shift instead of treating seeds as tasks."""
from pathlib import Path
import sys
import json
from statistics import mean
from lift_editor import sha, read, save


def summarize(d):
    design=read(d/'challenge.json')
    if (design['driver']!=sha(Path(__file__).with_name('lift_challenge_model.py')) or
            design['code']!=sha(Path(__file__).with_name('lift_challenge.py'))):
        raise ValueError('driver changed')
    for f,h in read(d/'manifest.json').items():
        if sha(d/f)!=h:
            raise ValueError(f)
    actions={**read(d/'programs.json'),**read(d/'astra.json')}
    cases={r['id']:r for r in read(d/'cases.json')}
    arms={name:{} for name in ('original','analytic',*design['arms'])}
    episodes=0
    hashes=[]
    for index in (0,4):
        panel=d/f'panel{index}'
        r=read(panel/'eval/report.json')
        lock=read(panel/'eval/lock.json')
        if r['lock']!=sha(panel/'eval/lock.json') or r['n']!=8 or r['split']!='transfer':
            raise ValueError('audit mismatch')
        hashes.append(sha(panel/'eval/report.json'))
        episodes+=r['episodes']
        for name,rows in r['arms'].items():
            for k,row in rows.items():
                program=lock['programs'][name][k]
                if k in arms[name] or (name in actions and program!=actions[name][k]):
                    raise ValueError('duplicate or mismatch')
                if row is None:
                    if program is not None:
                        raise ValueError('missing action')
                    arms[name][k]=None
                    continue
                for role in ('target','source'):
                    if (sum(row['successes'][role])!=row[role] or len(row['successes'][role])!=8 or
                        sha(panel/'eval'/name/k/(role+'.npz'))!=row['files'][role]):
                        raise ValueError('outcome mismatch')
                error=sum((v-cases[k]['correction'][i])**2 for i,v in program.items())**.5
                arms[name][k]=dict(program=program,target=row['target'],source=row['source'],error_mm=error*1000)
    totals={}
    for name,rows in arms.items():
        if set(rows)!=set(cases):
            raise ValueError('incomplete cases')
        valid=[v for v in rows.values() if v]
        totals[name]=dict(valid=len(valid),target=sum(v['target'] for v in valid),
              source=sum(v['source'] for v in valid),
              mean_error_mm=mean(v['error_mm'] for v in valid) if valid else None)
    return dict(episodes=episodes,report_hashes=hashes,totals=totals,cases=arms,design=design)


if __name__=='__main__':
    report=summarize(Path(sys.argv[1]))
    save(Path(sys.argv[2]),report)
    print(json.dumps(report['totals'],indent=2))
