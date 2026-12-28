import unittest
from unittest.mock import patch
import torch
from ai_lobpcg import worker
from .broker import *


class Screen(unittest.TestCase):
    def test_plan(self):
        jobs=schedule()
        self.assertEqual(jobs,schedule())
        for i in range(0,156,26):
            self.assertEqual([b["mode"] for b in jobs[i:i+13]],[b["mode"] for b in reversed(jobs[i+13:i+26])])
        self.assertEqual(len({tuple(b["gaps"]) for b in jobs if b["n"]==4096}),4)
        self.assertFalse(any(b["seed"] in (173,174) or b["orientation"]==318 for b in jobs))

    def test_selection(self):
        records=[dict(batch=b,rows=[dict(warmup=i==0,valid=True,valid_seconds=1) for i in range(4)]) for b in schedule()]
        self.assertEqual(nominate(records)["fixed"],"F17")
        for r in records[:13]:
            if r["batch"]["mode"]=="F17":
                r["rows"][1]["valid"]=False
        self.assertNotIn("F17",nominate(records)["ratios"])
        self.assertIn("blocked",nominate(records[:-1]))

    def test_reservation(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)/"batch"
            self.assertTrue(reserve(folder))
            folder.mkdir()
            with self.assertRaises(ValueError):
                reserve(folder)
            for name in FILES+["exit.json","reservation.json","result.json"]:
                (folder/name).touch()
            save(folder/"manifest.json",seal(folder))
            self.assertFalse(reserve(folder))
            (folder/"call-1.npz").write_text("bad")
            with self.assertRaises(ValueError):
                reserve(folder)

    def test_workers(self):
        torch.set_num_threads(1)
        data=fixture(512,[.1,.1],181,327)
        for b in schedule()[:13]:
            with self.subTest(mode=b["mode"]),tempfile.TemporaryDirectory() as tmp:
                path=Path(tmp)
                save(path/"worker.json",dict(task(512),device="cpu"))
                np.savez(path/"a.npz",matrix=data[0])
                np.save(path/"x.npy",data[1])
                (path/"solver.py").write_bytes(staged(b["mode"]))
                with patch.object(sys,"argv",["worker.py",tmp,"local"]):
                    worker.main(path)
                raw=lines(path/"worker-rows.jsonl")
                self.assertTrue(all(r["status"]=="RETURNED" for r in raw),raw[:1])
                result=validate_batch(path,b,data,False)
                self.assertTrue(all(r["valid"] for r in result["rows"]))
                compare(result,validate_batch(path,b,data,False))
                result["rows"][1]["valid_seconds"]=0
                with self.assertRaises(ValueError):
                    compare(result,validate_batch(path,b,data,False))
