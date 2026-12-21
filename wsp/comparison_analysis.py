"""Offline, manifest-bound paired analysis; does not authenticate rollout evidence."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import re
import statistics

ARMS = ('astra_reference', 'qwen_base', 'qwen_direct')
SHA = re.compile(r'^[0-9a-f]{64}$')


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def _id(value):
    return isinstance(value, str) and bool(value.strip())


def _int(value):
    return type(value) is int and value >= 0


def _sha(value):
    return isinstance(value, str) and bool(SHA.fullmatch(value))


def _key(row):
    return row['benchmark'], row['task'], row['run_seed']


def _percentile(values, p):
    ordered = sorted(values)
    offset = (len(ordered) - 1) * p
    lo = int(offset)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (offset - lo)


def validate(data):
    _require(isinstance(data, dict) and type(data.get('schema_version')) is int and data.get('schema_version') == 1, 'schema_version must be 1')
    _require(data.get('evidence_kind') in ('synthetic', 'research'), 'Explicit evidence_kind required')
    reg = data.get('registration')
    _require(isinstance(reg, dict), 'registration required')
    _require(_sha(data.get('registration_sha256')) and _hash(reg) == data['registration_sha256'], 'registration digest mismatch')
    editors = reg.get('editors', {})
    _require(set(editors) == set(ARMS), 'Exactly the three primary editor identities required')
    for arm, identity in editors.items():
        _require(isinstance(identity, dict) and _id(identity.get('model')) and _sha(identity.get('identity_sha256')), f'{arm}: model and frozen identity digest required')
    _require(editors['qwen_base']['identity_sha256'] != editors['qwen_direct']['identity_sha256'], 'Base and edited Qwen must have distinct checkpoint identities')
    protocols = reg.get('benchmarks', {})
    _require(isinstance(protocols, dict) and protocols, 'Registered benchmark protocols required')
    for name, protocol in protocols.items():
        _require(_id(name) and isinstance(protocol, dict), 'Invalid benchmark registration')
        for field in ('protocol_sha256', 'budget_sha256'):
            _require(_sha(protocol.get(field)), f'{name}: {field} required')
    expected = reg.get('trials')
    _require(isinstance(expected, list) and expected, 'Nonempty registered trials required')
    registry = {}
    task_clusters = {}
    for trial in expected:
        _require(isinstance(trial, dict), 'Invalid registered trial')
        _require(trial.get('benchmark') in protocols and _id(trial.get('task')) and _id(trial.get('cluster')) and _int(trial.get('run_seed')), 'Trial benchmark/task/cluster/run_seed required')
        key = _key(trial)
        _require(key not in registry, 'Duplicate registered trial')
        task = key[:2]
        _require(task not in task_clusters or task_clusters[task] == trial['cluster'], 'Task cluster changes across runs')
        task_clusters[task] = trial['cluster']
        episodes = trial.get('episodes')
        _require(isinstance(episodes, list) and episodes, 'Registered episode list required')
        pairs = []
        for episode in episodes:
            _require(isinstance(episode, dict) and _id(episode.get('condition')) and _int(episode.get('seed')), 'Episode condition/seed required')
            pairs.append((episode['condition'], episode['seed']))
        _require(len(pairs) == len(set(pairs)), 'Duplicate registered episode')
        registry[key] = (trial, set(pairs))
    _require(set(protocols) == {k[0] for k in registry}, 'Every benchmark needs registered trials')
    # The condition estimand must cover every task/run rather than silently changing populations.
    for name in protocols:
        condition_sets = {tuple(sorted({c for c, _ in pairs})) for key, (_, pairs) in registry.items() if key[0] == name}
        _require(len(condition_sets) == 1, 'Conditions must match across all tasks/runs in a benchmark')
    rows = data.get('results')
    _require(isinstance(rows, list), 'results list required')
    indexed = {}
    for row in rows:
        _require(isinstance(row, dict) and row.get('arm') in ARMS and _id(row.get('task')) and _int(row.get('run_seed')) and row.get('benchmark') in protocols, 'Invalid result trial identity')
        key = _key(row)
        _require(key in registry, 'Unregistered result trial')
        full = (row['arm'], key)
        _require(full not in indexed, 'Duplicate result trial')
        _require(row.get('editor_identity_sha256') == editors[row['arm']]['identity_sha256'], 'Editor identity differs from frozen registration')
        for field in ('protocol_sha256', 'budget_sha256'):
            _require(row.get(field) == protocols[key[0]][field], f'Result {field} mismatch')
        _require(row.get('status') in ('complete', 'infrastructure_failure'), 'Unknown result status')
        _require(type(row.get('program_valid')) is bool or (row['status'] == 'infrastructure_failure' and row.get('program_valid') is None), 'program_valid must be boolean, or null for unavailable infrastructure-failure generation')
        episodes = row.get('episodes')
        _require(isinstance(episodes, list), 'Episode list required')
        if row['status'] == 'infrastructure_failure':
            _require(not episodes and _id(row.get('failure_reason')), 'Infrastructure failures require reason and no invented episode outcomes')
        else:
            _require(_sha(row.get('selected_policy_sha256')), 'Selected robot policy identity required')
            observed = set()
            for episode in episodes:
                _require(isinstance(episode, dict) and _id(episode.get('condition')) and _int(episode.get('seed')), 'Invalid result episode identity')
                pair = (episode['condition'], episode['seed'])
                _require(pair not in observed, 'Duplicate result episode')
                observed.add(pair)
                _require(type(episode.get('success')) is bool and type(episode.get('violation')) is bool, 'Outcome fields must be booleans')
            _require(observed == registry[key][1], 'Missing or extra episodes against registered trial')
        indexed[full] = row
    _require(set(indexed) == {(a, k) for a in ARMS for k in registry}, 'Missing matched editor trial; report infrastructure failures explicitly')
    return reg, registry, indexed


def _metrics(rates):
    a, b, e = (rates[arm] for arm in ARMS)
    return {'astra_minus_base_pp': 100 * (a - b), 'astra_minus_edited_pp': 100 * (a - e), 'edited_minus_base_pp': 100 * (e - b)}


def analyze(data, *, bootstrap_samples=2000, seed=2026, confidence=0.95):
    _require(type(bootstrap_samples) is int and 100 <= bootstrap_samples <= 100000, 'bootstrap_samples must be 100..100000')
    _require(type(seed) is int, 'Integer bootstrap seed required')
    _require(type(confidence) in (int, float) and math.isfinite(confidence) and 0 < confidence < 1, 'confidence must be between 0 and 1')
    reg, registry, indexed = validate(data)
    result = {'schema_version': 1, 'evidence_kind': data['evidence_kind'], 'registration_sha256': data['registration_sha256'],
              'status': 'analyzed', 'estimator': 'Equal tasks; equal editing runs within task; equal episodes within run/condition',
              'uncertainty': {'method': 'paired task-cluster percentile bootstrap', 'samples': bootstrap_samples, 'seed': seed, 'confidence': confidence},
              'limitations': ['Input hashes bind declarations, not authentic rollouts, prior registration, serving identity, or semantic split independence.',
                             'No causal, novelty, equivalence or noninferiority decision is made.',
                             'Intervals are marginal and unadjusted for multiple comparisons; task-cluster bootstrap cannot repair a biased or tiny task sample.',
                             'Intervals condition on the selected checkpoint and collected runs; they do not include outer-search variability.',
                             'Equal deployment caps do not establish equal compute; costs, outer search budgets, random-edit controls and retention gates require separate audited analysis.'], 'benchmarks': {}}
    for benchmark in sorted(reg['benchmarks']):
        keys = sorted(k for k in registry if k[0] == benchmark)
        accounting = {}
        for arm in ARMS:
            rows = [indexed[(arm, k)] for k in keys]
            accounting[arm] = {'registered_trials': len(keys), 'completed_trials': sum(r['status'] == 'complete' for r in rows),
                               'infrastructure_failures': sum(r['status'] == 'infrastructure_failure' for r in rows),
                               'invalid_program_trials': sum(r['status'] == 'complete' and r['program_valid'] is False for r in rows),
                               'infrastructure_trials_with_observed_invalid_program': sum(r['status'] == 'infrastructure_failure' and r.get('program_valid') is False for r in rows),
                               'unavailable_generation_validity_trials': sum(r.get('program_valid') is None for r in rows),
                               'failure_reasons': dict(Counter(r['failure_reason'] for r in rows if r['status'] == 'infrastructure_failure'))}
        report = {'accounting': accounting, 'status': 'analyzed', 'conditions': {}}
        result['benchmarks'][benchmark] = report
        if any(v['infrastructure_failures'] for v in accounting.values()):
            report['status'] = 'incomplete_no_comparison'
            report['reason'] = 'Unobserved robot outcomes; no complete-case deletion or fabricated failure score.'
            result['status'] = 'incomplete'
            continue
        tasks = sorted({k[1] for k in keys})
        clusters = defaultdict(list)
        for task in tasks:
            first = next(k for k in keys if k[1] == task)
            clusters[registry[first][0]['cluster']].append(task)
        report.update(task_count=len(tasks), independent_cluster_count=len(clusters))
        if len(clusters) < 10:
            report['warning'] = 'Fewer than 10 independent task clusters: exploratory estimates only; bootstrap coverage may be poor. Ten is a warning threshold, not a power calculation.'
        conditions = sorted({c for c, _ in registry[keys[0]][1]})
        for condition in conditions:
            task_values = {}
            for task in tasks:
                runs = [k for k in keys if k[1] == task]
                task_values[task] = {arm: {outcome: statistics.mean(statistics.mean(ep[outcome] for ep in indexed[(arm, k)]['episodes'] if ep['condition'] == condition) for k in runs) for outcome in ('success', 'violation')} for arm in ARMS}
            def summarize(sampled_tasks, outcome):
                return {a: statistics.mean(task_values[t][a][outcome] for t in sampled_tasks) for a in ARMS}
            rates = summarize(tasks, 'success')
            metrics = _metrics(rates)
            gap = rates['astra_reference'] - rates['qwen_base']
            cond = {'success_rates': rates, 'violation_rates': summarize(tasks, 'violation'), **metrics,
                    'gap_closed_fraction': (rates['qwen_direct'] - rates['qwen_base']) / gap if gap > 0 else None,
                    'gap_closed_interval': None, 'gap_closed_note': 'Descriptive only; undefined when Astra does not exceed base; ratios near zero base gap are unstable.', 'intervals_pp': None}
            report['conditions'][condition] = cond
            if len(clusters) >= 2:
                rng = random.Random(seed)
                cluster_ids = sorted(clusters)
                samples = {m: [] for m in metrics}
                for _ in range(bootstrap_samples):
                    sampled = [t for cluster in rng.choices(cluster_ids, k=len(cluster_ids)) for t in clusters[cluster]]
                    for metric, value in _metrics(summarize(sampled, 'success')).items():
                        samples[metric].append(value)
                alpha = (1 - confidence) / 2
                cond['intervals_pp'] = {m: [_percentile(v, alpha), _percentile(v, 1-alpha)] for m, v in samples.items()}
            else:
                cond['interval_note'] = 'No across-task uncertainty interval with fewer than two independent clusters.'
    return result


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        _require(key not in result, f'Duplicate JSON key: {key}')
        result[key] = value
    return result


def load_input(path):
    return json.loads(Path(path).read_text(), object_pairs_hook=_unique_object)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('--bootstrap-samples', type=int, default=2000)
    parser.add_argument('--seed', type=int, default=2026)
    args = parser.parse_args(argv)
    try:
        result = analyze(load_input(args.input), bootstrap_samples=args.bootstrap_samples, seed=args.seed)
    except (ValueError, KeyError, TypeError) as exc:
        parser.exit(2, f'Invalid comparison evidence: {exc}\n')
    print(json.dumps(result, indent=2, allow_nan=False))
    return 2 if result['status'] == 'incomplete' else 0


if __name__ == '__main__':
    raise SystemExit(main())
