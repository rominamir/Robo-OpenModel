"""Compact study receipt. Run after the separate raw-trajectory audit."""
from pathlib import Path
import sys
from pt_eval import (check,read,sha,collect,save,DEV,TEST,scores,author_request,
                     evidence,guidance,queries,examples_text,ROOT,r)


def require(x,msg):
    if not x:
        raise ValueError(msg)


def summarize(rows,keys):
    valid=[rows[k] for k in keys if 'outcomes' in rows[k]]
    return dict(valid=len(valid),changed=sum(r['changed']>0 for r in valid),
                trials=len(valid)*(6 if keys[0] in DEV else 12),
                target=sum(r['outcomes'][0] for r in valid),
                source=sum(r['outcomes'][1] for r in valid),
                balanced=sum(min(r['outcomes']) for r in valid))


def report(d):
    check(d)
    lock=read(d/'freeze.json')
    audit=read(d/'audit.log')
    require(set(audit['batches'])=={'practice','baseline','demo','review','revision','screen','transfer'},'coverage')
    for stage,stats in audit['batches'].items():
        for k,pin in stats['hashes'].items():
            require(sha(d/stage/k)==pin,k)
    spec=read(d/'development.json')
    q=queries(d)
    require(spec['prompts']=={k:q[k] for k in DEV},'development')
    require(read(d/'deployment/fewshot.json')['prefix']==examples_text(d),'in-context')
    calls=d/'calls'
    rows={s:scores(d,s) for s in ('baseline','demo','review','revision','screen','transfer')}
    author1=guidance(read(d/'examples1.json'),
        dict(baseline=evidence(rows['baseline']),teacher=evidence(rows['demo'])),None)
    require(read(calls/'author1.prompt.json')['text']==author1,'first author')
    require(read(d/'q1.json')['gains']==read(calls/'author1.json')['program'],'initial gains')
    for k in DEV:
        for stage,arm in [('baseline','base'),('demo','demo'),('review','q1'),('revision','revision')]:
            stem=calls/(k+'-'+arm+'.json')
            require(read(stem)['program']==rows[stage][k][arm]['program'],stem)
            message=read(stem.with_suffix('.prompt.json'))['text']
            require(message.startswith(q[k]) and all(q[h] not in message for h in TEST),stem)
            if arm in ('base','q1'):
                require(message==q[k],stem)
    authors=read(d/'authors.json')
    second=author_request(d,read(d/'examples2.json'))
    for name,prefix in [('self','self'),('parent','parent'),('teacher','author')]:
        require(read(calls/(prefix+'2.prompt.json'))['text']==second,'author context')
        require(read(calls/(prefix+'2.json'))['program']==authors[name],'author binding')
    patches={}
    for name in ('q1',*authors,'noise'):
        meta=read(d/(name+'.json'))
        require(meta['sha256']==sha(d/(name+'.safetensors')),'checkpoint')
        if name in authors:
            require(authors[name]==meta['gains'],'gains')
        patches[name]=meta
    require(patches['teacher']['step']==patches['noise']['step'],'permuted step')
    summary={}
    for stage in ('screen','transfer'):
        programs=collect(d,stage)
        require(programs=={k:{a:x['program'] for a,x in v.items()} for k,v in rows[stage].items()},stage)
        panel={}
        for name in next(iter(rows[stage].values())):
            cases={k:v[name] for k,v in rows[stage].items()}
            if stage=='screen':
                panel[name]=summarize(cases,DEV)
            else:
                panel[name]=dict(faults=summarize(cases,TEST[:4]),sensor=summarize(cases,TEST[:2]),
                                 motor=summarize(cases,TEST[2:4]),healthy=cases['h5'].get('outcomes'),
                                 abstained=cases['h5']['program']==[])
        summary[stage]=panel
    summaries={f.name:read(f) for sub in [calls,d/'deployment'] for f in sub.glob('*.json')
               if not f.name.endswith('.prompt.json') and f.name not in ('queries.json','fewshot.json') and
               (sub==calls or f.name.startswith('h'))}
    return dict(scope='same actor, new fault axis, fixed before evaluation, no promotion',
                protocol=lock,freeze=sha(d/'freeze.json'),audit=audit,summary=summary,
                examples={i:read(d/('examples'+i+'.json')) for i in ('1','2')},
                patches=patches,authors=authors,results=rows,calls=summaries,
                report_driver=sha(__file__))


if __name__=='__main__':
    result=report(Path(sys.argv[1]))
    save(Path(sys.argv[2]),result)
    print(result['audit']['episodes'])
    for phase,table in result['summary'].items():
        for k,v in table.items():
            print(phase,k,v.get('faults',v),v.get('healthy'))
