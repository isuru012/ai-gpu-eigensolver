import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from stage_k.common import read,save,digest
from stage_l.design import plans,DEV,EVAL,grid
from stage_l.checkpoint import backup,restore

class Offline(unittest.TestCase):
    def test_grids(self):
        with tempfile.TemporaryDirectory() as tmp:
            for i,shape in enumerate(((32,64),(64,128))):
                p=Path(tmp)/str(i)
                grid(p,shape,3)
                self.assertGreater(read(p/"meta.json")["gap"],0)

    def test_crossed_and_a100(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp); f=d/"fixtures"; f.mkdir(); models=d/"models";models.mkdir()
            pins={}
            for name in (*DEV.values(),*EVAL):
                q=f/name;q.mkdir()
                n=8192 if "8192" in name or name.endswith("128") else 2048
                save(q/"meta.json",{"n":n})
                save(q/"manifest.json",{})
                pins[name]=digest(q/"manifest.json")
            save(f/"fixture-pins.json",pins)
            for name in ("local","cloud"): save(models/f"frozen-{name}.json",{})
            mockpins={n:digest(models/f"frozen-{n}.json") for n in ("local","cloud")}
            for gpu in ("3060ti","3090","a100"):
                for n,name in DEV.items():
                    save(models/f"{gpu}-{n}.json",dict(gpu=gpu,n=n,fixture=pins[name],
                         cost=dict(fp64=1,rho=.9,baseline=10,finish17=4)))
            with patch("stage_l.design.FROZEN",mockpins):
                for gpu,size in (("3060ti",60),("3090",60),("a100",14)):
                    dest=d/f"{gpu}.json";plans(f,dest,"full",gpu,models)
                    self.assertEqual(len(read(dest)),size)
                plans(f,d/"only.json","cost-only","3090",models)
                self.assertEqual(len(read(d/"only.json")),24)

    def test_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp); a=d/"a"; b=d/"b"; a.mkdir(); b.mkdir()
            (a/"fixtures").mkdir();(a/"runs").mkdir()
            save(a/"fixtures/fixture-pins.json",{})
            path=d/"c.tar"; backup(a,path);restore(path,b)
            self.assertEqual(read(b/"fixtures/fixture-pins.json"),{})
            with self.assertRaises(ValueError): restore(path,b)
