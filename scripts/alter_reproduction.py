"""Reanalyze pinned released ALTER episodes; never launches robotics or an editor."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import sys

COMMIT = '770e482888011db216801645a3971f4627831254'
RELEASE = '34349f603323864809f3b44d037432250d21ef9c'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    source = root / 'external/ALTER'
    commit = subprocess.check_output(['git', '-C', str(source), 'rev-parse', 'HEAD'], text=True).strip()
    require(commit == COMMIT, 'Upstream revision changed')
    require(not subprocess.check_output(['git', '-C', str(source), 'diff', 'HEAD', '--'], text=True), 'Tracked source modified')
    inputs, output = args.inputs.resolve(), args.output.resolve()
    manifest = json.loads((inputs/'download-manifest.json').read_text())
    require(manifest['revision'] == RELEASE, 'Release revision differs')
    for entry in manifest['files']:
        path = root / entry['path']
        require(sha(path) == entry['sha256'], 'Released evidence hash mismatch')
    output.mkdir(exist_ok=False)
    records = sorted((inputs/'release/records/table2_3').glob('*.jsonl'))
    require(len(records) == 7, 'Expected seven selected released arms')
    common_ids = None
    audits, derived = {}, []
    all_arm_map = json.loads((inputs/'arm_map.json').read_text())
    for path in records:
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        ids = [row['episode_id'] for row in rows]
        require(len(rows) == 600 and len(set(ids)) == 600, 'Expected600 unique episodes per arm')
        require(common_ids is None or set(ids) == common_ids, 'Unpaired selected arms')
        common_ids = set(ids)
        arms = {row['arm'] for row in rows}
        require(len(arms) == 1, 'Mixed arm file')
        arm = next(iter(arms))
        require(arm not in audits, 'Duplicate arm')
        require(all(row['split'] == 'heldout' and row.get('synthetic') is not True and row.get('fake') is not True for row in rows), 'Wrong evidence kind')
        require(all(type(row['success']) is int and row['success'] in (0,1) for row in rows), 'Nonbinary success')
        strict_path = path.with_suffix('.strict.json')
        strict = json.loads(strict_path.read_text())
        require(strict['arm'] == arm and strict['episodes_found'] == 600 and strict['plan_episodes'] == 600, 'Strict report identity mismatch')
        require({row['plan_sha256'] for row in rows} == {strict['plan_sha256']}, 'Strict plan mismatch')
        strict_rows = {row['episode_id']: row for row in strict['rows']}
        require(len(strict_rows) == len(strict['rows']), 'Duplicate strict episode')
        require(set(strict_rows) == {row['episode_id'] for row in rows if row['success'] == 1}, 'Strict coverage not all raw successes')
        require(all(type(row['strict']) is int and row['strict'] in (0,1) and row.get('error') is None for row in strict_rows.values()), 'Strict outcome/error invalid')
        tiers, task_rates = defaultdict(list), defaultdict(list)
        for row in rows:
            row['success_strict'] = strict_rows[row['episode_id']]['strict'] if row['success'] else 0
            tiers[row['tier']].append(row)
            task_rates[row['task_key']].append(row['success'])
        rates = {tier:100*statistics.mean(r['success'] for r in group) for tier, group in tiers.items()}
        srates = {tier:100*statistics.mean(r['success_strict'] for r in group) for tier, group in tiers.items()}
        matching = [a for row in all_arm_map['rows'] for a in row.get('arms',[]) if a.get('records') == 'records/table2_3/'+path.name]
        require(matching, 'Missing release arm map entry')
        require(all(abs(rates[t]-matching[0]['rates'][t]) < 0.011 for t in rates), 'Point rates disagree with release map')
        raw_count=sum(r['success'] for r in rows); strict_count=sum(r['success_strict'] for r in rows)
        require(strict['summary']['all']['successes'] == raw_count and strict['summary']['all']['accepted'] == strict_count, 'Strict aggregate mismatch')
        audits[arm] = {'episodes':600, 'rates_percent':rates, 'strict_rates_percent':srates,
                      'old_percent':statistics.mean(rates[t] for t in ('a','b1','b2','c')),
                      'strict_old_percent':statistics.mean(srates[t] for t in ('a','b1','b2','c')),
                      'per_task_success_percent':{t:100*statistics.mean(v) for t,v in task_rates.items()},
                      'raw_success_count':raw_count, 'strict_success_count':strict_count,
                      'matches_release_arm_map':True}
        dest=output/path.name
        dest.write_text(''.join(json.dumps(row)+'\n' for row in rows)); derived.append(str(dest))
    wanted=sorted(set(audits)-{'v044'})
    commands=[]
    for field in ('success','success_strict'):
        command=[sys.executable,str(source/'scripts/analysis/paper_tables.py'),'arms','--records',*derived,
                 '--arms',*wanted,'--ref','v044','--field',field,'--B','10000','--name','pilot1/frontier',
                 '--pair','C9_F03:S','--pair','p2a_edit:S','--pair','p2b_edit:S','--pair','p2c_edit:S','--pair','p2d_edit:S',
                 '--out',str(output/(field+'-analysis.json'))]
        with (output/(field+'.log')).open('w') as log:
            subprocess.run(command,cwd=source,stdout=log,stderr=subprocess.STDOUT,timeout=300,check=True)
        commands.append(command)
    receipt={'evidence_kind':'secondary_analysis_of_author_released_records','fresh_robot_episodes':0,
             'fresh_editor_sessions':0,'qwen_evaluation':False,'upstream_commit':COMMIT,'release_revision':RELEASE,
             'historical_episode_records':4200,'field_primary':'success','field_sensitivity':'success_strict',
             'full_frontier_reproduced':False,'arms':audits,'commands':commands,
             'input_manifest_sha256':sha(inputs/'download-manifest.json'),'arm_map_sha256':sha(inputs/'arm_map.json'),
             'script_sha256':sha(Path(__file__)),'artifact_hashes':{p.name:sha(p) for p in output.iterdir() if p.is_file()}}
    (output/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps({'status':'secondary_analysis_complete','receipt':str(output/'receipt.json')}))


if __name__ == '__main__':
    main()
