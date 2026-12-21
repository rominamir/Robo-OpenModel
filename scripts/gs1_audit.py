"""Validate fresh practice episode pairing and run upstream strict state rechecks."""
import sys, os, argparse, json, hashlib
from pathlib import Path
root=Path(__file__).resolve().parents[1]
data=root/'data/alter'
sys.path.insert(0,str(root/'external/ALTER'))
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('report',type=Path)
    p.add_argument('dirs',nargs='+',type=Path)
    args=p.parse_args()
    os.environ.update(WSP_DATA_ROOT=str(data/'sim'),WSP_BASE_POLICY=str(data/'base'),
        WSP_ARTIFACTS=str(data/'release'),LIBERO_CONFIG_PATH=str(data/'sim/libero/config'),
        CUDA_VISIBLE_DEVICES='0',MUJOCO_GL='egl',PYOPENGL_PLATFORM='egl',MUJOCO_EGL_DEVICE_ID='0')
    from wsp_eval import strict,evalrun as ev
    from wsp_policy.core.registry import build
    expected=None
    result={}
    ev.set_render({'offsamples':None})
    env=build('env','libero')
    try:
        for d in args.dirs:
            receipt=json.loads((d/'receipt.json').read_text())
            name=receipt['arm']
            plan=ev.load_plan(d/'subset.json')
            from gs1_run import IDS,PLAN
            parent=ev.load_plan(PLAN)
            if plan['new_task']!='libero_goal_swap:1' or plan['episodes']!=[e for e in parent['episodes'] if e['episode_id'] in IDS] or plan['render']!=parent['render']:
                raise ValueError('wrong gs1 scenes')
            if sorted(e['episode_id'] for e in plan['episodes'])!=sorted(IDS): raise ValueError('wrong panel')
            path=d/'eval'/name/'practice'
            meta=json.loads((path/'arm.json').read_text())
            if name in result or meta['fake'] or plan['split']!='practice':raise ValueError(name)
            records=ev.load_episodes(name,'practice',out_root=d/'eval',plan=plan,require_complete=True)
            if len(records)!=len(IDS) or any(r.get('fake') or r['adapter_sha256']!=meta['adapter_sha256'] for r in records):raise ValueError('invalid real episode coverage')
            if {r['tier'] for r in records}!={'new','a','anchor'} or plan['episodes_sha256']!=receipt['plan_sha256']:raise ValueError('practice panel mismatch')
            pairs=sorted((r['episode_id'],r['episode_seed'],r['noise'],r['tier'],r['obs0_sha256'],r['instruction']) for r in records)
            ident=[meta['base_sha256'],plan['episodes_sha256'],pairs]
            if expected and expected!=ident:raise ValueError('unmatched initial states '+name)
            expected=ident
            checks=strict.recheck_records(env,records,steps=strict.RECHECK_STEPS)
            if any(row['strict'] is None for row in checks):raise ValueError(str(checks))
            accepted={r['episode_id']:bool(r['strict']) for r in checks}
            if len(accepted)!=len(checks) or set(accepted)!={r['episode_id'] for r in records if r['success']==1}:raise ValueError('strict recheck coverage')
            result[name]=dict(source=str(d),adapter=meta['adapter_sha256'],records_sha256=ev.sha256_file(path/'episodes.jsonl'),checks=checks,
                results={r['episode_id']:dict(tier=r['tier'],raw=r['success'],strict=int(accepted.get(r['episode_id'],False)),steps=r['steps'],actions_sha256=r['actions_sha256']) for r in records})
    finally:env.close()
    with args.report.open('x') as f:json.dump(dict(scope='practice only',identity=expected,arms=result),f,indent=2)
if __name__=='__main__':main()
