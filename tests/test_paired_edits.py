import copy
import json
from pathlib import Path
import tempfile
import unittest

from wsp.common import digest, object_digest
from wsp.paired_edits import PairError, validate, export


class PairedEditTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.context = {"timing": "pre_action", "messages": [
            {"role": "system", "content": "Produce a bounded robot-weight patch."},
            {"role": "user", "content": "Inspect this training-only fixture."}]}
        self.actions = [{"parent_sha256": "a"*64, "hypothesis": "Public fixture hypothesis",
                         "edits": [{"tensor": "layer.weight", "indices": [i], "operation": "add", "values": [.1]}]}
                        for i in range(2)]
        self.pair = {"pair_id": "pair1", "task_id": "train/task", "benchmark_id": "synthetic",
                     "run_id": "run1", "partition": "train", "evidence_kind": "synthetic",
                     "protocol_sha256": "b"*64, "parent_sha256": "a"*64, "policy_seed": 13,
                     "scene_seeds": [1,2,3,4], "context": {}, "parent_evaluation": {}, "candidates": []}
        self.splits = {"train_task_ids": ["train/task"], "validation_task_ids": ["val/task"], "test_task_ids": ["test/task"]}
        self.policy = {"schema_version": 1, "min_target_gain": .25, "max_preserve_regression": 0., "min_pair_gain": .25}
        self.evals = [self.evaluation(0,4,None,"a"*64), self.evaluation(3,4,0,"c"*64), self.evaluation(1,4,1,"d"*64)]
        self.source = {"schema_version": 1, "evidence_kind": "synthetic", "task_splits": {}, "policy": {}, "pairs": []}

    def evaluation(self, target, preserve, action, checkpoint):
        return {"kind": "paired_edit_evaluation", **{k:self.pair[k] for k in
                ("partition","evidence_kind","task_id","benchmark_id","run_id","protocol_sha256","parent_sha256","policy_seed")},
                "context_sha256": "", "checkpoint_sha256": checkpoint,
                "patch_sha256": None if action is None else object_digest(self.actions[action]),
                "episodes": [{"seed": seed, "condition": condition, "success": i < successes, "violation": False}
                             for condition,successes in (("target",target),("preserve",preserve))
                             for i,seed in enumerate(self.pair["scene_seeds"])]}

    def save(self, name, value):
        path = self.root / name
        path.write_text(json.dumps(value))
        return {"path": name, "sha256": digest(path)}

    def write(self, bind_context=True):
        self.pair["context"] = self.save("context.json",self.context)
        if bind_context:
            for e in self.evals: e["context_sha256"] = self.pair["context"]["sha256"]
        self.pair["parent_evaluation"] = self.save("parent.json",self.evals[0])
        self.pair["candidates"] = [{"action": self.save(f"action{i}.json",self.actions[i]),
                                    "evaluation": self.save(f"eval{i}.json",self.evals[i+1]),
                                    "source_model": "synthetic-fixture"} for i in range(2)]
        self.source["task_splits"] = self.save("splits.json",self.splits)
        self.source["policy"] = self.save("policy.json",self.policy)
        self.source["pairs"] = [self.save("pair.json",self.pair)]
        self.save("source.json",self.source)
        return self.root / "source.json"

    def test_export_binds_evidence_and_excludes_outcomes_from_prompt(self):
        source = self.write()
        audit = export(source,self.root/"export")
        row = json.loads((self.root/"export/preferences.jsonl").read_text())
        self.assertEqual(set(row),{"prompt","chosen","rejected"})
        self.assertEqual(row["prompt"],self.context["messages"])
        self.assertEqual(json.loads(row["chosen"]),self.actions[0])
        self.assertEqual(audit["admitted"],1)
        self.assertEqual(audit["evidence_kind"],"synthetic")
        self.assertEqual(audit["pairs"][0]["reason"],"admissible_target_dominance")
        self.assertEqual(audit["preferences_sha256"],digest(self.root/"export/preferences.jsonl"))
        with self.assertRaises(PairError): export(source,self.root/"export")

    def test_retention_failure_loses_despite_higher_target(self):
        self.evals[1] = self.evaluation(4,3,0,"c"*64)
        self.evals[2] = self.evaluation(2,4,1,"d"*64)
        rows,audit = validate(self.write())
        self.assertEqual(json.loads(rows[0]["chosen"]),self.actions[1])
        self.assertEqual(audit["pairs"][0]["reason"],"only_one_admissible")

    def test_violation_failure_loses(self):
        self.evals[1]["episodes"][0]["violation"] = True
        rows,_ = validate(self.write())
        self.assertEqual(json.loads(rows[0]["chosen"]),self.actions[1])

    def test_tie_and_neither_admissible_are_excluded(self):
        for successes,reason in ((1,"tie_or_retention_tradeoff"),(0,"neither_admissible")):
            with self.subTest(successes=successes):
                self.evals[1] = self.evaluation(successes,4,0,"c"*64)
                self.evals[2] = self.evaluation(successes,4,1,"d"*64)
                rows,audit = validate(self.write())
                self.assertEqual(rows,[])
                self.assertEqual(audit["excluded"],1)
                self.assertEqual(audit["pairs"][0]["reason"],reason)

    def test_both_admissible_tradeoff_is_excluded(self):
        self.policy["max_preserve_regression"] = .25
        self.evals[1] = self.evaluation(4,3,0,"c"*64)
        self.evals[2] = self.evaluation(2,4,1,"d"*64)
        rows,audit = validate(self.write())
        self.assertEqual(rows,[])
        self.assertEqual(audit["pairs"][0]["reason"],"tie_or_retention_tradeoff")

    def test_parent_mismatch_rejected_even_with_valid_action_hash(self):
        self.actions[1]["parent_sha256"] = "e"*64
        self.evals[2]["patch_sha256"] = object_digest(self.actions[1])
        with self.assertRaisesRegex(PairError,"parent mismatch"): validate(self.write())

    def test_context_protocol_rng_checkpoint_mismatches_rejected(self):
        original = copy.deepcopy(self.evals)
        for key,value in (("context_sha256","f"*64),("protocol_sha256","f"*64),
                          ("policy_seed",99),("run_id","other-run"),("parent_sha256","f"*64)):
            with self.subTest(key=key):
                self.evals=copy.deepcopy(original)
                self.write()
                self.evals[2][key]=value
                with self.assertRaises(PairError): validate(self.write(bind_context=False))
        self.evals=copy.deepcopy(original)
        self.evals[0]["checkpoint_sha256"]="f"*64
        with self.assertRaises(PairError): validate(self.write())

    def test_missing_duplicate_unregistered_or_boolean_seed_rejected(self):
        original=copy.deepcopy(self.evals)
        for change in ("missing","duplicate","different_seed","boolean_seed"):
            with self.subTest(change=change):
                self.evals=copy.deepcopy(original)
                episodes=self.evals[2]["episodes"]
                if change=="missing": episodes.pop()
                elif change=="duplicate": episodes.append(episodes[0])
                elif change=="different_seed": episodes[0]["seed"]=9
                else: episodes[0]["seed"]=True
                with self.assertRaises(PairError): validate(self.write())

    def test_score_and_chosen_labels_rejected(self):
        self.evals[1]["target_score"] = .9
        with self.assertRaises(PairError): validate(self.write())
        del self.evals[1]["target_score"]
        self.pair["chosen"] = 0
        with self.assertRaises(PairError): validate(self.write())

    def test_heldout_or_mixed_evidence_rejected(self):
        self.pair["task_id"]="test/task"
        with self.assertRaises(PairError): validate(self.write())
        self.pair["task_id"]="train/task"
        self.source["evidence_kind"]="research"
        with self.assertRaises(PairError): validate(self.write())
        self.source["evidence_kind"]="synthetic"
        self.splits["test_task_ids"].append("train/task")
        with self.assertRaises(PairError): validate(self.write())

    def test_post_action_context_and_hidden_fields_rejected(self):
        self.context["timing"]="post_action"
        with self.assertRaises(PairError): validate(self.write())
        self.context["timing"]="pre_action"
        self.context["messages"][0]["reasoning"]="not allowed"
        with self.assertRaises(PairError): validate(self.write())
        del self.context["messages"][0]["reasoning"]
        self.context["messages"][0]["content"]="<think>not allowed</think>"
        with self.assertRaises(PairError): validate(self.write())

    def test_mutated_artifact_action_binding_and_nonfinite_policy_rejected(self):
        source=self.write()
        (self.root/"action0.json").write_text("{}")
        with self.assertRaisesRegex(PairError,"hash mismatch"):validate(source)
        self.evals[1]["patch_sha256"]="e"*64
        with self.assertRaises(PairError): validate(self.write())
        self.evals[1]["patch_sha256"]=object_digest(self.actions[0])
        self.policy["min_target_gain"]=float("nan")
        with self.assertRaises(ValueError): validate(self.write())

    def test_duplicate_pairs_and_identical_candidates_rejected(self):
        source=self.write()
        self.source["pairs"].append(self.source["pairs"][0])
        self.save("source.json",self.source)
        with self.assertRaises(PairError): validate(source)
        self.evals[2]["checkpoint_sha256"]=self.evals[1]["checkpoint_sha256"]
        with self.assertRaises(PairError):validate(self.write())

    def test_empty_export_retains_exclusion_audit(self):
        self.evals[1] = self.evaluation(0,4,0,"c"*64)
        self.evals[2] = self.evaluation(0,4,1,"d"*64)
        audit=export(self.write(),self.root/"empty")
        self.assertEqual((self.root/"empty/preferences.jsonl").read_text(),"")
        self.assertEqual(audit["excluded"],1)

    def test_source_model_mismatch_rejected(self):
        source=self.write()
        self.pair["candidates"][1]["source_model"]="different-editor"
        self.source["pairs"]=[self.save("pair.json",self.pair)]
        self.save("source.json",self.source)
        with self.assertRaisesRegex(PairError,"same source model"): validate(source)

    def test_action_hidden_reasoning_and_bad_episode_condition_rejected(self):
        self.actions[0]["hypothesis"]="<think>not allowed</think>"
        self.evals[1]["patch_sha256"]=object_digest(self.actions[0])
        with self.assertRaises(PairError):validate(self.write())
        self.actions[0]["hypothesis"]="Public fixture hypothesis"
        self.evals[1]["patch_sha256"]=object_digest(self.actions[0])
        self.evals[1]["episodes"][0]["condition"]=[]
        with self.assertRaises(PairError):validate(self.write())


if __name__ == "__main__":
    unittest.main()
