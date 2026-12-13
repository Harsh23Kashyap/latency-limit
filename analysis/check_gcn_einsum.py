"""Non-BLAS arithmetic control after macOS matmul warnings; no model retuning."""
from pathlib import Path
import json,numpy as np,torch
ROOT=Path(__file__).resolve().parents[1]
d=np.load(ROOT/'inputs/benchmark.npz');scores=np.load(ROOT/'results/first/scores.npz')['scores'];state=torch.load(ROOT/'inputs/help/data/nasbench201/checkpoint/help_max_corr.pt',weights_only=True,map_location='cpu')['model']
def w(k):return state['meta_learner.'+k].numpy().astype(np.float64)
def linear(x,name):return np.einsum('...i,ji->...j',x,w(name+'.weight'),optimize=False)+w(name+'.bias')
ids=np.arange(0,15625,499)[:32];largest=0.
for device in range(6):
 ref=d['latency'][device,d['hardware_reference_ids']].astype(np.float32);hw=((ref-ref.min())/(ref.max()-ref.min())).astype(np.float64)
 z=d['features'][ids].astype(np.float64);a=d['adjacency'][ids]
 for i in range(1,5):z=np.maximum(0,np.einsum('bij,bjk->bik',a,np.einsum('bij,jk->bik',z,w(f'gc{i}.weight'),optimize=False),optimize=False)+w(f'gc{i}.bias'))
 h=np.maximum(0,linear(hw,'fc_hw1'));h=np.maximum(0,linear(h,'fc_hw2'));z=np.column_stack([z[:,-1,:],np.broadcast_to(h,(len(z),len(h)))])
 z=np.maximum(0,linear(z,'fc3'));z=np.maximum(0,linear(z,'fc4'));actual=linear(z,'fc5').flatten();error=float(np.max(np.abs(actual-scores[device,ids])));assert np.isfinite(error) and error<1e-4;largest=max(largest,error)
result={'native_gcn_controls':192,'max_abs_error':largest,'backend':'numpy einsum optimize=False, no matmul or BLAS','passed':True,'reason':'additional arithmetic confirmation after macOS matmul warnings; no changed study outputs'}
(ROOT/'results/first/einsum-crosscheck.json').write_text(json.dumps(result,indent=2)+'\n');print(result)
