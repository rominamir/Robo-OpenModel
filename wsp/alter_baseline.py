"""Read-only ALTER baseline inventory and execution plan, not a study executor."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import re
import subprocess
from .common import digest, object_digest

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / 'configs/alter-baseline.json'
ARMS = ['astra_reference', 'qwen_base', 'qwen_direct']
ROLES = ['robot_base_policy', 'robot_starting_lora', 'libero_pro_assets', 'practice_plan',
         'heldout_plan', 'practice_baseline_records', 'input_moments', 'kernel_inputs',
         'native_runtime_lock', 'native_adapter_review']
COMPONENTS = ['hot_swap_equivalence_check', 'worker_launcher_supervisor',
              'starting_adapter_probe_generator', 'isolated_agent_driver',
              'direct_qwen_outer_evaluator']
INVARIANTS = ['matched_robot_start', 'matched_tools_observations', 'matched_practice_budget',
              'fresh_isolated_contexts', 'heldout_hidden', 'published_programs_hidden',
              'fixed_qwen_across_final_tasks', 'paper_replay_separate',
              'native_single_editor_no_added_reviewer', 'submitted_policy_selection',
              'native_permitted_reference_inputs_preserved', 'published_solution_hyperparameters_hidden',
              'outer_editor_final_outcomes_hidden']
PAPER_BUDGET = {'practice_episodes': 200, 'probes': 15, 'kernel_runs': 150,
                'tool_calls': 120, 'wall_seconds': 14400}


def load_json(path):
    def pairs(items):
        out = {}
        for key, value in items:
            if key in out:
                raise ValueError('Duplicate JSON key')
            out[key] = value
        return out
    return json.loads(Path(path).read_text(), object_pairs_hook=pairs,
                      parse_constant=lambda _: (_ for _ in ()).throw(ValueError('Nonfinite JSON')))


def _sha(value, n=64):
    return isinstance(value, str) and re.fullmatch('[0-9a-f]{'+str(n)+'}', value) is not None


def source_identity(path):
    """Hash checked-out tracked bytes, including modifications, without importing source."""
    path = Path(path).resolve()
    def git(*args):
        return subprocess.run(['git', '-C', str(path), *args], capture_output=True,
                              check=True, timeout=30).stdout
    commit = git('rev-parse', 'HEAD').decode().strip()
    names = git('ls-files', '-z').decode().strip('\0').split('\0')
    if not names or any(not n for n in names):
        raise ValueError('Empty source checkout')
    hashes = {}
    for name in names:
        file = path / name
        if file.is_symlink() or not file.is_file() or path not in file.resolve().parents:
            raise ValueError('Source files must be regular tracked files within checkout')
        hashes[name] = digest(file)
    return {'commit': commit, 'tracked_files': len(hashes), 'tracked_content_sha256': object_digest(hashes)}


def plan(config):
    return {'baseline': 'ALTER', 'execution_implemented': False,
            'evidence_tracks': [
                {'id': 'cpu_toy', 'claim': 'Official numerical implementation checks on synthetic matrices'},
                {'id': 'released_record_analysis', 'claim': 'Secondary analysis of authors\' released episodes; no fresh robot runs'},
                {'id': 'published_program_replay', 'claim': 'Replay existing programs on original policy/assets; not editor capability'},
                {'id': 'fresh_editor_comparison', 'claim': 'New matched Astra/base-Qwen/direct-Qwen sessions and held-out evaluation'}],
            'fresh_arms': ARMS, 'required_asset_roles': ROLES,
            'missing_executor_components': COMPONENTS,
            'next_actions': ['Pin actual release revision and selected asset file manifests',
                             'Reproduce CPU checks and separately analyze released outcomes',
                             'Verify native policy load, normalization, hot-swap equivalence and unchanged baseline episodes',
                             'Implement isolated fresh-session drivers and enforce matching resource limits',
                             'Register development/selection/final cohorts and freeze one useful directly edited Qwen',
                             'Run fresh paired editor sessions; independently analyze target and retention outcomes'],
            'limits': 'Plan and doctor never execute downloaded code, agents, simulations, or API calls.'}


def doctor(config, root=ROOT):
    root = Path(root).resolve()
    issues = []
    if type(config.get('schema_version')) is not int or config.get('schema_version') != 1 or config.get('baseline') != 'ALTER':
        issues.append('Expected ALTER schema version 1')
    if config.get('qwen_update_method') != 'direct_non_gradient_pretrained_weights':
        issues.append('Direct pretrained Qwen edit objective must remain explicit')
    source = config.get('source', {})
    source_ok = False
    try:
        location = root / source['path']
        actual = source_identity(location)
        expected = {k: source.get(k) for k in actual}
        source_ok = actual == expected and _sha(source.get('commit'), 40)
        if not source_ok:
            issues.append('ALTER checked-out source identity differs from pinned commit/content')
    except (KeyError, ValueError, OSError, subprocess.SubprocessError):
        issues.append('ALTER source checkout unavailable or invalid')

    def artifact(ref, label):
        if not isinstance(ref, dict) or set(ref) != {'path', 'sha256'} or not isinstance(ref.get('path'), str) or not ref['path'] or not _sha(ref.get('sha256')):
            issues.append(label + ': missing pinned artifact')
            return False
        path = root / ref['path']
        if not path.is_file() or digest(path) != ref['sha256']:
            issues.append(label + ': missing file or digest mismatch')
            return False
        return True

    asset_status = {}
    assets = config.get('assets', {})
    for role in ROLES:
        # Each role is an explicit list, including every file consumed for that role.
        refs = assets.get(role)
        if not isinstance(refs, list) or not refs:
            issues.append(role + ': no pinned asset files')
            asset_status[role] = False
        else:
            checks = [artifact(ref, role) for ref in refs]
            asset_status[role] = all(checks)
    for component in COMPONENTS:
        artifact(config.get('integration_evidence', {}).get(component), component)
    fresh = config.get('fresh_comparison', {})
    if fresh.get('arms') != ARMS:
        issues.append('Register Astra/base-Qwen/direct-Qwen as distinct fresh-session arms')
    for key in INVARIANTS:
        if fresh.get(key) is not True:
            issues.append('Required comparison invariant: ' + key)
    for name in ['registered_protocol', 'registered_budget', 'registered_cohorts',
                 'frozen_editor_identities', 'independent_integration_review']:
        artifact(fresh.get(name), name)
    if config.get('author_reference_budget') != PAPER_BUDGET:
        issues.append('Author reference limits differ; declare an explicit adapted protocol')
    prior = {}
    for stage in ('cpu_toy', 'released_record_analysis'):
        refs = config.get('setup_evidence', {}).get(stage, [])
        checks = [artifact(ref, stage) for ref in refs] if isinstance(refs, list) else []
        prior[stage] = {'artifact_hashes_verified': bool(checks) and all(checks),
                        'scope': 'Recorded setup evidence only; not fresh-session readiness'}
    return {'baseline': 'ALTER', 'status': 'blocked', 'source_verified': source_ok,
            'setup_evidence': prior,
            'asset_file_checks': asset_status, 'configuration_ready': not issues,
            'fresh_execution_ready': False, 'execution_implemented': False,
            'issues': issues,
            'execution_blockers': ['No integrated fresh ALTER study executor or endpoint isolation/measurement adapter',
                                   'Direct Qwen development/selection and paired native rollout integration remain required'],
            'trust_boundary': 'Checks local declared file hashes only; cannot prove complete assets, safe sandbox, actual outcomes or prior registration.',
            'evidence_scope': 'CPU toy checks, released-result analysis, published-program replay and new agent trials are separate evidence tracks.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['plan', 'doctor'])
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--root', type=Path, default=ROOT)
    args = parser.parse_args()
    try:
        config = load_json(args.config)
        if not isinstance(config, dict):
            raise ValueError('Object config required')
        result = plan(config) if args.command == 'plan' else doctor(config, args.root)
    except (ValueError, TypeError, OSError) as exc:
        parser.exit(2, 'Invalid baseline configuration: ' + str(exc) + '\n')
    print(json.dumps(result, indent=2, allow_nan=False))
    return 2 if args.command == 'doctor' else 0


if __name__ == '__main__':
    raise SystemExit(main())
