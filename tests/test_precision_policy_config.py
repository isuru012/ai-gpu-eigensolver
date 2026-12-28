import json
import unittest

from precision_policy_search.config import parse, deterministic_candidates


class PolicyConfigTests(unittest.TestCase):
    def test_grid_round_trip_and_uniqueness(self):
        candidates=list(deterministic_candidates())
        self.assertEqual(len(candidates),29)
        self.assertEqual({p["family"] for p in candidates[:4]},{"fp64","fixed","size","cost"})
        encoded=[json.dumps(p,sort_keys=True) for p in candidates]
        self.assertEqual(len(set(encoded)),29)
        self.assertEqual([parse(p) for p in encoded],candidates)

    def test_schema_rejects_unbounded_fields(self):
        for item in ('{"family":"fixed","step":true}', '{"family":"fixed","step":8,"step":17}',
                     '{"family":"cost","cadence":5,"horizon":3,"floor_multiplier":1,"margin_percent":NaN}',
                     '{"family":"size","cmd":"python"}','["fixed",17]','{"family":"fixed","step":999}'):
            with self.subTest(item=item), self.assertRaises(ValueError):
                parse(item)
