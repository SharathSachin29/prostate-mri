import unittest,tempfile,json,ast
from pathlib import Path
from src.v3.integrity import *
from src.v3.geometry import *
from src.v3.risk import decide,score,matched_random,validate_source_rows,FEATURES
from src.v3.run import MODES

class V3Integrity(unittest.TestCase):
    def rec(self,pid,site,path):
        return {"patient_id":pid,"site":site,"image_path":str(path),"label_path":"/inaccessible/target.nii.gz"}
    def test_split_valid(self):
        self.assertTrue(verify_splits([self.rec("a","HK","a")],[self.rec("b","BMC","b")],[self.rec("c","UCL","c")],"UCL"))
    def test_split_patient_overlap(self):
        with self.assertRaises(ValueError):verify_splits([self.rec("a","HK","a")],[self.rec("a","BMC","b")],[self.rec("c","UCL","c")],"UCL")
    def test_split_site_overlap(self):
        with self.assertRaises(ValueError):verify_splits([self.rec("a","UCL","a")],[self.rec("b","BMC","b")],[self.rec("c","UCL","c")],"UCL")
    def test_split_image_overlap(self):
        with self.assertRaises(ValueError):verify_splits([self.rec("a","HK","a")],[self.rec("b","BMC","a")],[self.rec("c","UCL","c")],"UCL")
    def test_target_schema_no_label(self):
        with tempfile.TemporaryDirectory() as t:
            img=Path(t)/"image";img.write_bytes(b"only-image")
            r=target_image_records([self.rec("a","UCL",img)])
            self.assertEqual(set(r[0]),IMAGE_FIELDS)
            self.assertTrue(records_identity(validate_target(r,"UCL"),labeled=False))
            with self.assertRaises(ValueError):validate_target([{**r[0],"label_path":"hidden"}],"UCL")
    def test_provenance_missing_and_tamper(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/"model.pt";p.write_bytes(b"a");ident={"fold":"HK"}
            with self.assertRaises(ValueError):verify_artifact(p,ident)
            seal(p,ident);self.assertEqual(verify_artifact(p,ident),p)
            with self.assertRaises(ValueError):verify_artifact(p,{"fold":"BMC"})
            p.write_bytes(b"b")
            with self.assertRaises(ValueError):verify_artifact(p,ident)
    def test_immutable_config(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/"x.json";write_once(p,{"a":1});write_once(p,{"a":1})
            with self.assertRaises(ValueError):write_once(p,{"a":2})
    def test_2p5d_edge(self):
        self.assertEqual(adjacent_indices(0,1),(0,0,0))
        self.assertEqual(adjacent_indices(0,4),(0,0,1))
        self.assertEqual(adjacent_indices(3,4),(2,3,3))
    def test_recovery_single_gap(self):
        b=(0,0,10,10)
        boxes,status=recover_boxes([b,None,b],[.8,.4,.8],[b,b,b])
        self.assertEqual(boxes,[b,b,b]);self.assertEqual(status[1],"recovered_uncertain")
    def test_recovery_rejects_background_and_edges(self):
        b=(0,0,10,10)
        boxes,_=recover_boxes([None,b,None,b,None],[.8,.8,.1,.8,.8],[b,b,b,b,b])
        self.assertEqual(boxes,[None,b,None,b,None])
        boxes,_=recover_boxes([b,None,b],[.8,.9,.8],[b,None,b]);self.assertIsNone(boxes[1])
    def test_gate_risk_direction(self):
        cfg={"enabled":True,"features":["x"],"mean":[0],"scale":[1],"coef":[1],"intercept":0,"threshold":.5}
        self.assertLess(score({"x":-1},cfg),score({"x":1},cfg))
        self.assertEqual(decide({"x":-1},False,cfg)[0],"accept")
        self.assertEqual(decide({"x":1},False,cfg)[0],"reject")
        self.assertEqual(decide({"x":-1},True,cfg)[0],"reject")
        self.assertEqual(decide({},False,{"enabled":False})[0],"skip")
    def test_matched_coverage(self):
        a=["accept","reject","accept","skip","reject"]
        for seed in range(10):self.assertEqual(matched_random(a,seed).count("accept"),2)
    def test_source_calibration_leakage(self):
        r={"patient_id":"x","site":"HK","gain":.1,"features":{f:1. for f in FEATURES}}
        self.assertIsNone(validate_source_rows([r],"UCL"))
        with self.assertRaises(ValueError):validate_source_rows([r],"HK")
    def test_noncolliding_variants(self):
        self.assertFalse(set(MODES)&{f"B{i}" for i in range(9)})
    def test_baseline_protection(self):
        r=verify_baseline(Path(__file__).resolve().parents[1]);self.assertGreater(r["protected_count"],0);self.assertFalse(r["changed"])
    def test_inference_has_no_label_read_calls(self):
        tree=ast.parse((Path(__file__).resolve().parents[1]/"src/v3/run.py").read_text())
        fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=="infer")
        self.assertFalse(any(isinstance(n,ast.Constant) and isinstance(n.value,str) and "evaluation_labels.json" in n.value for n in ast.walk(fn)))
        self.assertFalse(any(isinstance(n,ast.Name) and n.id=="label_volume" for n in ast.walk(fn)))

if __name__=="__main__":unittest.main()
