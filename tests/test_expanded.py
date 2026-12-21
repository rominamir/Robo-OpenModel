import hashlib
import json
from pathlib import Path
import unittest


class ExpandedEvidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.docs=Path(__file__).resolve().parents[1]/"docs"
        cls.data=json.loads((cls.docs/"expanded-results.json").read_text())

    def test_frozen_panel(self):
        report=self.data
        prior=json.loads((self.docs/"rewrite-confirm.json").read_text())
        plan=report["plan"]
        self.assertEqual(plan["freeze"],prior["freeze_sha256"])
        tasks=set(map(tuple,plan["tasks"]))
        self.assertEqual(len(tasks),6)
        self.assertFalse(tasks.intersection(map(tuple,plan["excluded"])))
        edits=report["programs"]["edited"]
        swap=report["programs"]["swap"]
        self.assertEqual(set(edits),{f"{m}-{s}-{t}" for s,t in tasks for m in plan["models"]})
        self.assertNotIn("swap",report["panel"])
        for k,v in edits.items():
            self.assertEqual(v["freeze"],plan["freeze"])
            self.assertEqual(swap[k]["freeze"],v["freeze"])
            self.assertNotEqual(swap[k]["prompt_sha256"],v["prompt_sha256"])
            for a in ("astra","base"):
                self.assertEqual(v["prompt_sha256"],report["programs"][a][k]["prompt_sha256"])
            self.assertEqual(k in report["changed_after_swap"],v["program"]!=swap[k]["program"])

    def test_paired_results(self):
        r=self.data
        for arm,rows in r["panel"].items():
            self.assertEqual(set(rows),set(r["observed"]))
            counted=[]
            for k,row in rows.items():
                if "invalid" in row:
                    self.assertNotIn("episodes",row)
                    continue
                source=r["panel"]["source"][k]
                self.assertEqual(row["model"],source["model"])
                if arm!="source":
                    code=r["plan"]["control"] if arm=="padding" else r["programs"][arm][k]["program"]
                    self.assertEqual(hashlib.sha256(code.encode()).hexdigest(),row["patch"]["code_sha256"])
                seen={e["initial_sha256"] for e in r["observed"][k]["episodes"]}
                self.assertEqual([e["index"] for e in row["episodes"]],r["plan"]["splits"]["score"])
                for a,b in zip(source["episodes"],row["episodes"],strict=True):
                    self.assertNotIn(b["initial_sha256"],seen)
                    for field in ("suite","task","index","seed","initial_sha256"):
                        self.assertEqual(a[field],b[field])
                    counted.append((a["success"],b["success"]))
            total=r["summary"]["all"][arm]
            self.assertEqual(total["total"],len(counted))
            self.assertEqual(total["successes"],sum(y for x,y in counted))
            self.assertEqual(total["gained"],sum(y>x for x,y in counted))
            self.assertEqual(total["lost"],sum(y<x for x,y in counted))
