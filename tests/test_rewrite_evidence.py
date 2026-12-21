import hashlib
import json
import unittest
from pathlib import Path


class Evidence(unittest.TestCase):
    def test_frozen_reports(self):
        docs=Path(__file__).resolve().parents[1]/"docs"
        first,second=[json.loads((docs/f"rewrite-{name}.json").read_text())
                      for name in ("first","confirm")]
        self.assertEqual(first["freeze_sha256"],second["freeze"]["parent"])
        self.assertEqual(first["freeze"],second["parent"])
        seen=set(map(tuple,first["plan"]["fit"]))
        for report in (first,second):
            tasks=set(map(tuple,report["plan"]["transfer"]))
            self.assertFalse(tasks & seen)
            seen.update(tasks)
            for arm,cases in report["panel"].items():
                for key,row in cases.items():
                    if "invalid" in row:
                        continue
                    if arm in report["programs"]:
                        code=report["programs"][arm][key]["program"]
                        self.assertEqual(hashlib.sha256(code.encode()).hexdigest(),row["patch"]["code_sha256"])
                    self.assertEqual(row["wins"],sum(e["success"] for e in row["episodes"]))
                    self.assertEqual([e["initial_sha256"] for e in row["episodes"]],
                        [e["initial_sha256"] for e in report["panel"]["source"][key]["episodes"]])
        self.assertEqual({x["freeze"] for x in second["programs"]["edited"].values()},
                         {second["freeze_sha256"]})
