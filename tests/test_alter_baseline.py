import copy
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from wsp.alter_baseline import (ARMS, COMPONENTS, PAPER_BUDGET, ROLES, INVARIANTS, doctor,
                               load_json, plan, source_identity)
from wsp.common import digest


class AlterBaselineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        repo = self.root / 'source'; repo.mkdir()
        (repo / 'README.md').write_text('Synthetic source fixture, not ALTER.\n')
        subprocess.run(['git', 'init', '-q', str(repo)], check=True)
        subprocess.run(['git', '-C', str(repo), 'add', 'README.md'], check=True)
        subprocess.run(['git', '-C', str(repo), '-c', 'user.name=Fixture', '-c', 'user.email=fixture@example.invalid', 'commit', '-qm', 'fixture'], check=True)
        self.cfg = {'schema_version': 1, 'baseline': 'ALTER',
                    'qwen_update_method': 'direct_non_gradient_pretrained_weights',
                    'source': {'path': 'source', **source_identity(repo)},
                    'assets': {r: [] for r in ROLES},
                    'integration_evidence': {r: None for r in COMPONENTS},
                    'author_reference_budget': PAPER_BUDGET.copy(),
                    'fresh_comparison': {'arms': ARMS}}

    def test_plan_separates_evidence_tracks(self):
        result = plan(self.cfg)
        self.assertFalse(result['execution_implemented'])
        self.assertEqual(len(result['evidence_tracks']), 4)
        self.assertEqual(result['fresh_arms'], ARMS)

    def test_missing_assets_block_despite_verified_source(self):
        result = doctor(self.cfg, self.root)
        self.assertTrue(result['source_verified'])
        self.assertFalse(result['fresh_execution_ready'])
        self.assertFalse(result['configuration_ready'])
        self.assertFalse(any(result['asset_file_checks'].values()))

    def test_modified_source_detected(self):
        (self.root / 'source/README.md').write_text('Modified after registration')
        self.assertFalse(doctor(self.cfg, self.root)['source_verified'])

    def test_wrong_commit_detected(self):
        self.cfg['source']['commit'] = '0' * 40
        self.assertFalse(doctor(self.cfg, self.root)['source_verified'])

    def test_source_symlink_rejected(self):
        file = self.root / 'source/README.md'
        file.unlink(); file.symlink_to(self.root / 'elsewhere')
        (self.root / 'elsewhere').write_text('content')
        self.assertFalse(doctor(self.cfg, self.root)['source_verified'])

    def test_partial_asset_list_does_not_pass(self):
        file = self.root / 'asset'; file.write_text('synthetic')
        self.cfg['assets']['robot_base_policy'] = [{'path': 'asset', 'sha256': digest(file)}, {'path': 'missing', 'sha256': 'a'*64}]
        self.assertFalse(doctor(self.cfg, self.root)['asset_file_checks']['robot_base_policy'])

    def test_hash_bound_assets(self):
        file = self.root / 'asset'; file.write_text('synthetic')
        self.cfg['assets']['robot_base_policy'] = [{'path': 'asset', 'sha256': digest(file)}]
        self.assertTrue(doctor(self.cfg, self.root)['asset_file_checks']['robot_base_policy'])
        file.write_text('changed')
        self.assertFalse(doctor(self.cfg, self.root)['asset_file_checks']['robot_base_policy'])

    def test_no_ready_path_from_fake_complete_metadata(self):
        file = self.root / 'artifact'; file.write_text('{}')
        ref = {'path': 'artifact', 'sha256': digest(file)}
        self.cfg['assets'] = {r: [ref] for r in ROLES}
        self.cfg['integration_evidence'] = {r: ref for r in COMPONENTS}
        for name in INVARIANTS:
            self.cfg['fresh_comparison'][name] = True
        for name in ['registered_protocol','registered_budget','registered_cohorts','frozen_editor_identities','independent_integration_review']:
            self.cfg['fresh_comparison'][name] = ref
        result = doctor(self.cfg, self.root)
        self.assertTrue(result['configuration_ready'])
        self.assertFalse(result['fresh_execution_ready'])
        self.assertFalse(result['execution_implemented'])
        self.assertEqual(result['status'], 'blocked')

    def test_boolean_schema_rejected(self):
        self.cfg['schema_version'] = True
        self.assertIn('Expected ALTER schema version 1', doctor(self.cfg, self.root)['issues'])

    def test_objective_cannot_be_replaced_by_robot_lora(self):
        self.cfg['qwen_update_method'] = 'robot_lora'
        self.assertTrue(any('Direct pretrained' in x for x in doctor(self.cfg, self.root)['issues']))

    def test_reference_budget_changes_reported(self):
        self.cfg['author_reference_budget']['practice_episodes'] = 5
        self.assertTrue(any('Author reference' in x for x in doctor(self.cfg, self.root)['issues']))

    def test_duplicate_json_rejected(self):
        file = self.root / 'bad.json'; file.write_text('{"baseline":"ALTER","baseline":"other"}')
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            load_json(file)


if __name__ == '__main__':
    unittest.main()
