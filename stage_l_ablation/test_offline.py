"""Offline tests for the real registered schedules and the locked prior."""
import tempfile
import unittest
from pathlib import Path
from stage_k.common import read,save
from stage_l_ablation.preflight import verify

class Ablation(unittest.TestCase):
    def test_registered_plan_and_mutation_rejection(self):
        root=Path("stage-l-work")
        p=root/"plans/3060ti-cost-only.json"
        prior,mem=verify(root,p,"3060ti")
        self.assertEqual((prior["baseline"],prior["finish17"]),(40,31))
        self.assertGreater(mem,0)
        with tempfile.TemporaryDirectory() as d:
            for k in ("rho","fp64"):
                rows=read(p)
                rows[0]["cost"][k]*=2
                bad=Path(d)/(k+".json")
                save(bad,rows)
                with self.assertRaisesRegex(ValueError,"ordering or batch"):
                    verify(root,bad,"3060ti")

    def test_both_execution_schedules_hold_identical_costs(self):
        local=read(Path("stage-l-work/plans/3060ti-cost-only.json"))
        cloud=read(Path("stage_l_ablation/3090-cost-only.json"))
        m=lambda rows:{(Path(r["fixture"]).name,r["label"]):r["cost"] for r in rows}
        self.assertEqual(m(local),m(cloud))
        self.assertEqual(len(m(local)),24)
        self.assertEqual(len({tuple(r["cost"][k] for k in ("rho","baseline","finish17")) for r in local}),1)

if __name__=="__main__":unittest.main()
