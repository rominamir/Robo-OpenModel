"""Synthetic data only: these tests are not robotics evidence."""
import copy
import unittest
import tempfile
from pathlib import Path

from wsp.comparison_analysis import ARMS, _hash, analyze, load_input


def fixture(tasks=3, benchmarks=('repair',)):
    reg = {'editors': {arm: {'model': arm, 'identity_sha256': str(i+1)*64} for i, arm in enumerate(ARMS)},
           'benchmarks': {b: {'protocol_sha256': 'a'*64, 'budget_sha256': 'b'*64} for b in benchmarks}, 'trials': []}
    rows = []
    for b in benchmarks:
        for t in range(tasks):
            trial = {'benchmark': b, 'task': f't{t}', 'cluster': f'family{t}', 'run_seed': 11,
                     'episodes': [{'condition': c, 'seed': s} for c in ('target', 'preserve') for s in (1,2)]}
            reg['trials'].append(trial)
            for arm in ARMS:
                rows.append({'benchmark': b, 'task': trial['task'], 'run_seed': 11, 'arm': arm,
                             'editor_identity_sha256': reg['editors'][arm]['identity_sha256'],
                             **reg['benchmarks'][b], 'status': 'complete', 'program_valid': True,
                             'selected_policy_sha256': 'c'*64,
                             'episodes': [{**ep, 'success': arm != 'qwen_base' if ep['condition'] == 'target' else True,
                                           'violation': False} for ep in trial['episodes']]})
    return {'schema_version': 1, 'evidence_kind': 'synthetic', 'registration': reg, 'registration_sha256': _hash(reg), 'results': rows}


class ComparisonTests(unittest.TestCase):
    def run_analysis(self, data):
        return analyze(data, bootstrap_samples=100)

    def test_known_paired_effect_and_retention_separate(self):
        report = self.run_analysis(fixture())
        self.assertEqual(report['evidence_kind'], 'synthetic')
        cond = report['benchmarks']['repair']['conditions']
        self.assertEqual(cond['target']['edited_minus_base_pp'], 100)
        self.assertEqual(cond['target']['gap_closed_fraction'], 1)
        self.assertEqual(cond['preserve']['edited_minus_base_pp'], 0)
        self.assertIsNone(cond['preserve']['gap_closed_fraction'])
        self.assertEqual(cond['target']['intervals_pp']['edited_minus_base_pp'], [100, 100])
        self.assertIn('exploratory', report['benchmarks']['repair']['warning'])

    def test_one_cluster_no_interval(self):
        data = fixture()
        for t in data['registration']['trials']:
            t['cluster'] = 'shared_lineage'
        data['registration_sha256'] = _hash(data['registration'])
        report = self.run_analysis(data)['benchmarks']['repair']
        self.assertEqual(report['independent_cluster_count'], 1)
        self.assertIsNone(report['conditions']['target']['intervals_pp'])

    def test_missing_arm_fails(self):
        data = fixture(); data['results'].pop()
        with self.assertRaisesRegex(ValueError, 'Missing matched'):
            self.run_analysis(data)

    def test_duplicate_row_fails(self):
        data = fixture(); data['results'].append(copy.deepcopy(data['results'][0]))
        with self.assertRaisesRegex(ValueError, 'Duplicate result trial'):
            self.run_analysis(data)

    def test_missing_episode_fails(self):
        data = fixture(); data['results'][0]['episodes'].pop()
        with self.assertRaisesRegex(ValueError, 'Missing or extra episodes'):
            self.run_analysis(data)

    def test_outcome_integer_rejected(self):
        data = fixture(); data['results'][0]['episodes'][0]['success'] = 1
        with self.assertRaisesRegex(ValueError, 'booleans'):
            self.run_analysis(data)

    def test_frozen_identity_and_protocol(self):
        for field in ('editor_identity_sha256', 'protocol_sha256', 'budget_sha256'):
            data = fixture(); data['results'][0][field] = 'f'*64
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.run_analysis(data)

    def test_registration_binding(self):
        data = fixture(); data['registration']['trials'][0]['task'] = 'altered'
        with self.assertRaisesRegex(ValueError, 'digest mismatch'):
            self.run_analysis(data)

    def test_explicit_infrastructure_failure_blocks_comparison(self):
        data = fixture(); row = data['results'][0]
        row.update(status='infrastructure_failure', episodes=[], failure_reason='simulator unavailable')
        report = self.run_analysis(data)
        self.assertEqual(report['status'], 'incomplete')
        self.assertEqual(report['benchmarks']['repair']['conditions'], {})
        self.assertEqual(report['benchmarks']['repair']['accounting']['astra_reference']['infrastructure_failures'], 1)

    def test_infra_failure_cannot_invent_outcomes(self):
        data = fixture(); data['results'][0].update(status='infrastructure_failure', failure_reason='crash')
        with self.assertRaisesRegex(ValueError, 'no invented'):
            self.run_analysis(data)

    def test_benchmarks_separate(self):
        report = self.run_analysis(fixture(benchmarks=('repair','synthesis')))
        self.assertEqual(set(report['benchmarks']), {'repair','synthesis'})
        self.assertNotIn('aggregate', report)

    def test_reproducible_bootstrap_nonconstant_tasks(self):
        data = fixture(5)
        for row in data['results']:
            if row['task'] in ('t1','t2') and row['arm'] == 'qwen_direct':
                for ep in row['episodes']:
                    ep['success'] = False
        a = self.run_analysis(data); b = self.run_analysis(data)
        self.assertEqual(a,b)
        ci = a['benchmarks']['repair']['conditions']['target']['intervals_pp']['edited_minus_base_pp']
        self.assertLess(ci[0], ci[1])

    def test_equal_task_weighting_not_pooled_episodes(self):
        data = fixture(2)
        # Replicate the successful first task's run; weighting across tasks must remain equal.
        trial = copy.deepcopy(data['registration']['trials'][0]); trial['run_seed'] = 12
        data['registration']['trials'].append(trial)
        for row in list(data['results']):
            if row['task'] == 't0':
                extra = copy.deepcopy(row); extra['run_seed'] = 12; data['results'].append(extra)
            elif row['arm'] == 'qwen_direct':
                for ep in row['episodes']:
                    ep['success'] = False
        data['registration_sha256'] = _hash(data['registration'])
        rate = self.run_analysis(data)['benchmarks']['repair']['conditions']['target']['success_rates']['qwen_direct']
        self.assertEqual(rate, .5)

    def test_invalid_program_separate_from_actual_policy_outcomes(self):
        data = fixture(); data['results'][0]['program_valid'] = False
        report = self.run_analysis(data)['benchmarks']['repair']
        self.assertEqual(report['accounting']['astra_reference']['invalid_program_trials'], 1)
        self.assertEqual(report['conditions']['target']['success_rates']['astra_reference'], 1)

    def test_boolean_schema_rejected(self):
        data = fixture(); data['schema_version'] = True
        with self.assertRaisesRegex(ValueError, 'schema_version'):
            self.run_analysis(data)

    def test_duplicate_json_keys_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'input.json'
            path.write_text('{"outer": {"outcome": true, "outcome": false}}')
            with self.assertRaisesRegex(ValueError, 'Duplicate JSON key'):
                load_input(path)

    def test_unknown_infrastructure_generation_not_invalid(self):
        data = fixture(); row = data['results'][0]
        row.update(status='infrastructure_failure', episodes=[], failure_reason='endpoint unavailable', program_valid=None)
        accounting = self.run_analysis(data)['benchmarks']['repair']['accounting']['astra_reference']
        self.assertEqual(accounting['invalid_program_trials'], 0)
        self.assertEqual(accounting['unavailable_generation_validity_trials'], 1)

    def test_unclipped_negative_closure(self):
        data = fixture()
        for row in data['results']:
            for ep in row['episodes']:
                ep['success'] = (row['arm'] == 'astra_reference' or (row['arm'] == 'qwen_base' and ep['seed'] == 1))
        cond = self.run_analysis(data)['benchmarks']['repair']['conditions']['target']
        self.assertEqual(cond['gap_closed_fraction'], -1)


if __name__ == '__main__':
    unittest.main()
