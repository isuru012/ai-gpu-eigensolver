import tempfile
from unittest import TestCase,mock
import sys
import torch
from ai_lobpcg import worker
from .broker import *
from .trace import partition


class Stage(TestCase):
    def test_budget(self):
        r=registration()
        self.assertEqual(len(r["jobs"]),12)
        self.assertEqual(len(set(r["payloads"].values())),4)
        with self.assertRaises(ValueError):
            staged("M3e")

    def test_reservations(self):
        with tempfile.TemporaryDirectory() as tmp:
            f=Path(tmp)/"batch"
            self.assertTrue(reserve(f))
            f.mkdir()
            with self.assertRaises(ValueError):
                reserve(f)
            for name in FILES+["exit.json","reservation.json","result.json"]:
                (f/name).touch()
            save(f/"manifest.json",seal(f))
            self.assertFalse(reserve(f))
            (f/"operations.json").write_text("changed")
            with self.assertRaises(ValueError):
                reserve(f)

    def test_disjoint(self):
        self.assertEqual(partition([(1,5,"a"),(2,6,"b"),(3,4,"a")]),dict(a=1,overlap=3,b=1))

    def test_worker(self):
        torch.set_num_threads(1)
        data=fixture(512,[.1,.1],171)
        for mode in MODES:
            with self.subTest(mode=mode),tempfile.TemporaryDirectory() as tmp:
                path=Path(tmp)
                np.savez(path/"a.npz",matrix=data[0])
                np.save(path/"x.npy",data[1])
                save(path/"worker.json",dict(task(512),device="cpu"))
                (path/"solver.py").write_bytes(staged(mode))
                with mock.patch.object(sys,"argv",["worker.py",tmp,"local"]):
                    worker.main(path)
                print(mode,(path/"worker-rows.jsonl").read_text()[-420:])
                report=validate_batch(path,dict(n=512,mode=mode),data,False)
                self.assertTrue(all(r["valid"] for r in report["rows"]))
                self.assertTrue(report["profile"]["operator_rows"])
                with self.assertRaises(ValueError):
                    summarize(path,read(path/"operands.json"),True)

    def test_correlation(self):
        def event(cat,name,ts,dur,c=0):
            return dict(ph="X",cat=cat,name=name,tid=1,ts=ts,dur=dur,args=dict(correlation=c))
        events=[event("user_annotation","P.solve",5,20),
                event("user_annotation","P.op.0",8,3),
                event("cuda_driver","cuLaunchKernel",9,1,1),
                event("kernel","gemm",12,6,1),
                event("cuda_runtime","cudaStreamSynchronize",11,10,2),
                event("gpu_memcpy","Memcpy HtoD",1,1),
                event("gpu_memcpy","Memcpy DtoH",2,1)]
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            save(folder/"operations.json",{"traceEvents":events})
            (folder/"shapes.jsonl").write_text(json.dumps(dict(op="aten::mm",shapes=[[8,8],[8,2]],
                count=1,cpu_us=1,device_us=6,memory=0)))
            summary=summarize(folder,[dict(kind="operator",output="torch.float32")])
            self.assertEqual(summary["device_exclusive_us"],dict(product32=6,uncovered=14))
            self.assertEqual(summary["host_api_us"]["sync"],10)

    def test_tamper(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"record.json"
            save(path,{"a":1})
            with self.assertRaises(FileExistsError):
                save(path,{"a":2})
