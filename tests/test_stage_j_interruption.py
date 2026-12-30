import unittest

from stage_j_reconcile import state
from stage_j_execution.controller import console_feedback
from precision_policy_search import experiment


class StageJInterruptionTests(unittest.TestCase):
    def test_interrupted_receipts_cannot_create_a_timing_or_eligibility(self):
        rows=state.unscored_rows()
        self.assertEqual([r["id"] for r in rows],["call-1","call-2","call-3"])
        self.assertTrue(all(r["status"]=="INTERRUPTED" and not r["valid"] for r in rows))
        self.assertTrue(all(r[k] is None for r in rows for k in
                           ("solver_seconds","total_seconds","valid_seconds")))
        self.assertEqual(experiment.nominate({3:{"fixture":rows}},{"fixture":1.}),"M0")
        submitted=[dict(**row,workload="fixture",repeat=i) for i,row in enumerate(rows,1)]
        a=console_feedback("runtime_only",submitted)
        self.assertTrue(all("numerical" not in row and row["solver_seconds"] is None for row in a))
