"""Parse pinned released measurements and architectures; do not evaluate predictions."""
from pathlib import Path
import hashlib,json,sys
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
DEVICES=['titan_rtx_256','gold_6226','fpga','pixel2','raspi4','eyeriss']
def main():
 p=ROOT/'inputs/help/data/nasbench201'
 with torch.serialization.safe_globals([(np._core.multiarray._reconstruct,'numpy.core.multiarray._reconstruct'),np.ndarray,np.dtype,type(np.dtype('float32')),type(np.dtype('int64')),type(np.dtype('float64'))]):
  arch=torch.load(p/'architecture.pt',map_location='cpu',weights_only=True)
 assert len(arch)==15625
 sys.path.insert(0,str(ROOT/'sources/help'))
 from utils import add_global_node
 features=np.stack([add_global_node(x['operation'],False).numpy() for x in arch])
 adjacency=np.stack([add_global_node(x['adjacency_matrix'],True).numpy() for x in arch])
 latency=np.array([torch.load(p/f'latency/{d}.pt',map_location='cpu',weights_only=True) for d in DEVICES],dtype=np.float64)
 refs=np.array(torch.load(p/'hardware_embedding_index.pt',map_location='cpu',weights_only=True),dtype=np.int64)
 assert features.shape==(15625,9,8) and adjacency.shape==(15625,9,9)
 assert latency.shape==(6,15625) and np.isfinite(latency).all() and (latency>0).all()
 assert len(set(refs))==10
 np.savez_compressed(ROOT/'inputs/benchmark.npz',features=features,adjacency=adjacency,latency=latency,hardware_reference_ids=refs)
 splits=[]
 pool=[i for i in range(15625) if i not in set(refs)]
 for seed in range(8):
  order=sorted(pool,key=lambda i:hashlib.sha256(f'latency-limit-v1:{seed}:{i}'.encode()).hexdigest())
  splits.append({'seed':seed,'fit20':order[:20],'calibration20':order[20:40],'fit40':order[:40],'test1024':order[40:1064]})
 out={'devices':DEVICES,'hardware_reference_ids':refs.tolist(),'splits':splits,'benchmark_sha256':hashlib.sha256((ROOT/'inputs/benchmark.npz').read_bytes()).hexdigest(),'schema':{'architectures':15625,'features':[15625,9,8],'latency':[6,15625]},'state':'parsed_unscored','latency_units':'milliseconds, source-released per-device measurements; no new local hardware timing'}
 (ROOT/'inputs/cohort.json').write_text(json.dumps(out,indent=2)+'\n')
 print(json.dumps({k:v for k,v in out.items() if k!='splits'},indent=2))
if __name__=='__main__':main()
