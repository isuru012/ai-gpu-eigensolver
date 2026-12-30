import tempfile
import unittest
from unittest.mock import patch
from . import broker as c


class Confirm(unittest.TestCase):
    def test_archived_batch_check(self):
        reg=c.registration()
        b=c.screen.registration()["jobs"][0]
        folder=c.screen.ROOT/"batch-000"
        self.assertFalse(c.reserve(folder))
        data=c.fixture(b["n"],b["gaps"],b["seed"],b["orientation"])
        c.compare(c.read(folder/"result.json"),c.check(folder,b,data,reg))

    def test_identity(self):
        reg=c.registration()
        self.assertEqual(set(reg["payloads"]),{"F17","M3d","M0"})
        self.assertEqual(len(reg["jobs"]),48)
        self.assertEqual(len({(b["mode"],b["n"],tuple(b["gaps"]),b["seed"]) for b in c.schedule()}),48)
        for m,h in reg["payloads"].items():
            self.assertEqual(c.sha256(c.staged(m)).hexdigest(),h)

    def test_failure(self):
        records=[dict(batch=b,rows=[dict(valid=True,warmup=i==0,valid_seconds=1) for i in range(4)]) for b in c.schedule()]
        self.assertEqual(c.summarize(records)["F17"]["complete_speedup"],1.)
        records[1]["rows"][1]["valid"]=False
        self.assertIsNone(c.summarize(records)["F17"]["complete_speedup"])

    def test_pause(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(c,"ROOT",c.Path(tmp)),patch.object(c,"fixture") as generate,patch.object(c,"collect") as collect:
            c.run("pause")
            self.assertTrue((c.ROOT/"PAUSE").exists())
            generate.assert_not_called()
            collect.assert_not_called()
