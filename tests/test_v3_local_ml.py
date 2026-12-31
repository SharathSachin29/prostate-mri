"""Must run in the existing WSL environment. Synthetic tests are not MRI benchmarks."""
import tempfile,unittest
from pathlib import Path
import numpy as np
import torch
import nibabel as nib
from src.v3.data import save_mask,image_volume,metrics
from src.v3.tta import roi_weights,entropy,mean_region,candidate,V3TTAConfig
from src.v3.locator import locator_input,make_locator
from src.v3.risk import fit_risk,FEATURES

class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__();self.medsam=torch.nn.Linear(1,1);self.medsam.requires_grad_(False)
        self.adapter=torch.nn.Conv2d(1,1,1)
    def snapshot_adapter_state(self):return {k:v.detach().cpu().clone() for k,v in self.adapter.state_dict().items()}
    def restore_adapter_state(self,v):self.adapter.load_state_dict(v)
    def forward_from_embeddings(self,e,b,output_size):return {"logits":self.adapter(e),"iou_preds":self.adapter(e).mean().reshape(1,1)}
class LocalV3(unittest.TestCase):
    def test_locator_shape(self):
        self.assertEqual(locator_input(np.ones((16,16,1),dtype=np.float32),0,"L2").shape,(3,192,192))
        with torch.no_grad():self.assertEqual(tuple(make_locator("L2").eval()(torch.zeros(1,3,192,192)).shape),(1,1,192,192))
    def test_roi_excludes_background(self):
        p=torch.full((1,1,8,8),.5);p[...,:4,:4]=.99
        w=roi_weights(p,[0,0,512,512]);self.assertLess(float(mean_region(entropy(p),w)),float(entropy(p).mean()))
    def test_rollback_and_isolation(self):
        torch.manual_seed(2);m=Tiny();before=m.snapshot_adapter_state();emb=torch.ones(1,1,8,8)
        cfg=V3TTAConfig(steps=1,lr=.001)
        a=candidate(m,emb,(1,1,6,6),(8,8),cfg,12,.7,.5)
        b=candidate(m,emb,(1,1,6,6),(8,8),cfg,12,.7,.5)
        self.assertTrue(np.array_equal(a["candidate"],b["candidate"]))
        self.assertTrue(all(torch.equal(v,m.snapshot_adapter_state()[k]) for k,v in before.items()))
        self.assertGreater(a["features"]["gradient_norm"],0)
        self.assertTrue(all(p.grad is None for p in m.medsam.parameters()))
    def test_metric_empty_and_mm(self):
        a=np.zeros((5,5,5),bool);self.assertEqual(metrics(a,a,(1,1,3))["dice"],1.)
        self.assertIsNone(metrics(a,a,(1,1,3))["hd95"])
        a[2,2,1]=True;b=np.zeros_like(a);b[2,2,2]=True
        self.assertEqual(metrics(a,b,(1,1,3))["hd95"],3.)
    def test_image_only_and_orientation(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/"image.nii.gz";aff=np.diag([-1,2,3,1]);img=nib.Nifti1Image(np.ones((3,4,5),np.float32),aff);nib.save(img,p)
            i,c,v=image_volume({"patient_id":"test","site":"HK","image_path":str(p)})
            out=Path(t)/"mask.nii.gz";save_mask(out,v>0,i,c);pred=nib.load(out)
            self.assertTrue(np.allclose(pred.affine,img.affine));self.assertEqual(pred.shape,img.shape)
    def test_risk_synthetic(self):
        rows=[]
        for i,site in enumerate(("HK","BIDMC","BMC")):
            for j in range(8):
                harmful=j%2==0
                rows.append({"site":site,"patient_id":f"{i}-{j}","gain":-.1 if harmful else .1,"features":{f:float(harmful) for f in FEATURES}})
        r=fit_risk(rows,"UCL");self.assertIn("enabled",r)


class TargetStageTest(unittest.TestCase):
    def test_sealed_predictions_without_any_target_labels(self):
        from unittest.mock import patch
        from src.v3 import run
        from src.v3.integrity import write_json,seal,digest,records_identity,sha256
        from src.v3.tta import V3TTAConfig
        from dataclasses import asdict
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);p=root/"image.nii.gz"
            nib.save(nib.Nifti1Image(np.ones((8,8,2),np.float32),np.eye(4)),p)
            rows=[{"patient_id":"UCL_fixture","site":"UCL","image_path":str(p)}]
            x={"seed":42};write_json(root/"target_images.json",rows)
            write_json(root/"target_identity.json",{"manifest":digest(rows),"content":digest(records_identity(rows,False))})
            write_json(root/"training_complete.json",{})
            cfg={"config":asdict(V3TTAConfig()),"risk":{"enabled":False},"confidence_range":[0,1],
                 "entropy_threshold":0.,"training_marker_sha256":sha256(root/"training_complete.json")}
            write_json(root/"calibration.json",cfg);seal(root/"calibration.json",x)
            m=Tiny();m.parameter_summary=lambda:{"adapter_params":2}
            spec={"variant":"L0","threshold":.35,"recover":False}
            l=torch.nn.Linear(1,1)
            def loc(*args):return [(1,1,6,6)]*2,[.8]*2,["detected"]*2,np.zeros((8,8,2),bool)
            with patch.object(run,"require_frozen"),patch.object(run,"identity",return_value=x),patch.object(run,"foundation",return_value=(m,torch.device("cpu"))),patch.object(run,"trained",return_value=({"L0":l},{"L0":spec,"selected":spec},{},m.snapshot_adapter_state())),patch("src.v3.train.loc_predict",side_effect=loc),patch("src.v3.data.Embeddings.get",return_value=torch.ones(1,1,8,8)),patch("torch.cuda.synchronize"),patch("torch.cuda.reset_peak_memory_stats"),patch("torch.cuda.max_memory_allocated",return_value=0):
                run.infer(root,"UCL","fixture",deployment_only=False)
            self.assertTrue((root/"predictions/UCL_fixture/B15.nii.gz").exists())
            self.assertFalse((root/"evaluation_labels.json").exists())

if __name__=="__main__":unittest.main()
