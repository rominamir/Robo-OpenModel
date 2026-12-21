"""Local synthetic audit fixtures; never evidence for a robotics result."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from safetensors.numpy import save_file
from wsp.common import digest, object_digest
from wsp.direct_study import CAPABILITIES, DEFAULT_CONFIG, _load, doctor, plan, reference_gap
from wsp.model_patches import checkpoint_manifest


class DirectStudyTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.config = _load(DEFAULT_CONFIG)

    def artifact(self, name, value):
        path = self.root / name
        path.write_text(json.dumps(value))
        return {'path': name, 'sha256': digest(path)}

    def ready_fixture(self):
        c = self.config
        model = self.root / 'model'
        model.mkdir()
        (model / 'config.json').write_text('{}')
        save_file({'model.layers.0.mlp.up_proj.weight': np.zeros((2, 2), dtype=np.float32)}, str(model / 'model.safetensors'))
        c['editor'].update(checkpoint_path='model', checkpoint_manifest=self.artifact('model-manifest.json', checkpoint_manifest(model)), allowed_tensors=['model.layers.0.mlp.up_proj.weight'], step_limits={'max_changed': 1, 'max_abs_delta': .1, 'max_l2_delta': .1}, cumulative_limits={'max_changed': 2, 'max_abs_delta': .2, 'max_l2_delta': .2})
        for name, e in c['endpoints'].items():
            if name == 'astra':
                e.update(transport='codex_subscription', command=[sys.executable], paid=False, base_url=None)
            else:
                e['snapshot'] = 'fixture-checkpoint-identity'
            verification = {k: e.get(k) for k in ('model', 'snapshot', 'base_url', 'transport', 'identity_policy')}
            verification.update(access_verified=True, capabilities=['text', 'image', 'tool_calls'], command_digest=object_digest(e.get('command')))
            e['verification'] = self.artifact(name + '.json', verification)
        for key in c['budgets']:
            c['budgets'][key] = 100
        c['promotion_gate'] = {'min_target_gain': .01, 'max_retention_regression': .01, 'max_invalid_rate': .1}
        c['cohorts'] = {split: [{'task_id': split, 'lineage_group': split, 'benchmark_id': 'smolvla-repair'}] for split in ('development', 'selection', 'final')}
        for b in c['benchmarks']:
            name = b['id']
            b.update(status='verified', max_episodes_per_trial=2, max_editor_calls_per_trial=2, adapter_command=[sys.executable])
            b['protocol'] = self.artifact(name + '-protocol.json', {'benchmark_id': name, 'capabilities': sorted(CAPABILITIES[name])})
            asset = self.artifact(name + '-asset.json', {'synthetic': True})
            b['assets'] = [dict(asset, source_url='https://example.invalid/fixture', license='test')]
            evidence = self.artifact(name + '-evidence.json', {'benchmark_id': name, 'kind': 'fresh_native_baseline', 'research_evidence': True, 'episodes': [{'fixture': True}]})
            b['integration_review'] = self.artifact(name + '-review.json', {'benchmark_id': name, 'approved': True, 'worker_id': 'fixture-worker', 'reviewer_id': 'fixture-reviewer', 'protocol_sha256': b['protocol']['sha256'], 'assets_digest': object_digest(b['assets']), 'adapter_command_digest': object_digest(b['adapter_command']), 'baseline_evidence': evidence})
        return c

    def audit(self, **kwargs):
        return doctor(self.config, self.root, **kwargs)

    def test_template_blocked(self):
        result = self.audit()
        self.assertFalse(result['configuration_ready'])
        self.assertFalse(result['execution_ready'])

    def test_configuration_never_enables_execution(self):
        self.ready_fixture()
        result = self.audit()
        self.assertEqual(result['issues'], [])
        self.assertTrue(result['configuration_ready'])
        self.assertFalse(result['execution_ready'])
        self.assertEqual(result['status'], 'blocked')

    def test_plan_has_independent_stage_reviews(self):
        stages = plan(self.config)['stages']
        self.assertEqual([s['id'] for s in stages], ['assets', 'baseline', 'qwen_patch', 'development', 'freeze', 'final', 'report'])
        self.assertTrue(all(s['worker'] != s['reviewer'] for s in stages))

    def test_extra_checkpoint_file_invalidates_manifest(self):
        self.ready_fixture()
        (self.root / 'model' / 'unlisted.json').write_text('{}')
        self.assertTrue(any('checkpoint bytes/layout' in x for x in self.audit()['issues']))

    def test_changed_asset_rejected(self):
        self.ready_fixture()
        (self.root / self.config['benchmarks'][0]['assets'][0]['path']).write_text('changed')
        self.assertTrue(any('asset missing or changed' in x for x in self.audit()['issues']))

    def test_wisp_reward_feedback_rejected(self):
        self.ready_fixture()
        self.config['benchmarks'][1]['editor_feedback'] = 'success_labels'
        self.assertTrue(any('exclude explicit success/reward' in x for x in self.audit()['issues']))

    def test_cross_split_lineage_rejected(self):
        self.ready_fixture()
        self.config['cohorts']['final'][0]['lineage_group'] = 'development'
        self.assertTrue(any('lineage overlap' in x for x in self.audit()['issues']))

    def test_paid_route_needs_budget_and_auth(self):
        self.ready_fixture()
        e = self.config['endpoints']['astra']
        e.update(transport='openai_responses', base_url='https://api.openai.com/v1', paid=True, auth_env='STUDY_TEST_AUTH')
        self.config['budgets']['api_usd_cap'] = None
        with patch.dict('os.environ', {}, clear=True):
            issues = self.audit()['issues']
        self.assertTrue(any('authentication environment' in x for x in issues))
        self.assertTrue(any('dollar cap' in x for x in issues))

    def test_access_probe_does_not_replace_native_verification(self):
        self.ready_fixture()
        self.config['endpoints']['astra']['verification'] = None
        self.assertTrue(any('astra endpoint verification' in x for x in self.audit()['issues']))

    def test_final_requires_sealed_bytes_and_control(self):
        self.ready_fixture()
        issues = self.audit(phase='final')['issues']
        self.assertTrue(any('Frozen direct-Qwen release' in x for x in issues))
        self.assertTrue(any('random Qwen-edit control' in x for x in issues))

    def test_forged_release_hash_cannot_authorize_final(self):
        self.ready_fixture()
        c = self.config
        c['frozen_release'] = self.artifact('release.json', {'sealed': True, 'update_method': c['qwen_update_method'], 'checkpoint_manifest_sha256': 'a' * 64, 'protocol_sha256': object_digest({'benchmarks': c['benchmarks'], 'cohorts': c['cohorts']}), 'checkpoint_path': 'missing', 'checkpoint_manifest': c['editor']['checkpoint_manifest']})
        self.assertTrue(any('Sealed candidate verification' in x for x in self.audit(phase='final')['issues']))

    def test_credentials_and_nonfinite_json_rejected(self):
        self.config['api_key'] = 'test'
        with self.assertRaises(ValueError):
            self.audit()
        path = self.root / 'bad.json'
        for text in ('{"x":1,"x":2}', '{"x":NaN}', '{"x":1e999}'):
            path.write_text(text)
            with self.assertRaises(ValueError):
                _load(path)

    def test_gap_closure_denominator_and_unclipped_values(self):
        self.assertIsNone(reference_gap(.5, .6, .4)['gap_closed_fraction'])
        self.assertAlmostEqual(reference_gap(.2, .8, .5)['gap_closed_fraction'], 2)
        self.assertLess(reference_gap(.5, .2, .8)['gap_closed_fraction'], 0)
        for bad in (True, float('nan'), 2):
            with self.assertRaises(ValueError):
                reference_gap(bad, .5, .8)


if __name__ == '__main__':
    unittest.main()
