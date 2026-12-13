"""Independent affine/decision arithmetic and NumPy GCN controls."""
from pathlib import Path
import json,sys
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
def affine(x,y,ids):
 xx=x[ids];yy=y[ids];dx=xx-xx.mean();slope=float(np.sum(dx*(yy-yy.mean()))/np.sum(dx*dx));return np.array([yy.mean()-slope*xx.mean(),slope])
def numpy_gcn(features,adj,hw,state):
 def weight(k):return state['meta_learner.'+k].numpy().astype(np.float64)
 z=features.astype(np.float64)
 for i in range(1,5):z=np.maximum(0,np.einsum('bij,bjk->bik',adj,np.einsum('bij,jk->bik',z,weight(f'gc{i}.weight'),optimize=False),optimize=False)+weight(f'gc{i}.bias'))
 z=z[:,-1,:]
 h=np.maximum(0,hw@weight('fc_hw1.weight').T+weight('fc_hw1.bias'));h=np.maximum(0,h@weight('fc_hw2.weight').T+weight('fc_hw2.bias'))
 z=np.column_stack([z,np.broadcast_to(h,(len(z),len(h)))])
 for layer in ['fc3','fc4']:z=np.maximum(0,z@weight(layer+'.weight').T+weight(layer+'.bias'))
 return (z@weight('fc5.weight').T+weight('fc5.bias')).flatten()
def main():
 folder=Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results/first';data=np.load(ROOT/'inputs/benchmark.npz');cohort=json.loads((ROOT/'inputs/cohort.json').read_text());scores=np.load(folder/'scores.npz')['scores'];models=json.loads((folder/'models.json').read_text());records=json.loads((folder/'records.json').read_text());assert scores.shape==(6,15625) and np.isfinite(scores).all()
 state=torch.load(ROOT/'inputs/help/data/nasbench201/checkpoint/help_max_corr.pt',weights_only=True,map_location='cpu')['model'];largest=0.
 ids=np.arange(0,15625,499)[:32];assert len(ids)==32
 for d in range(6):
  ref=data['latency'][d,data['hardware_reference_ids']].astype(np.float32);hw=((ref-ref.min())/(ref.max()-ref.min())).astype(np.float64)
  actual=numpy_gcn(data['features'][ids],data['adjacency'][ids],hw,state);error=float(np.max(np.abs(actual-scores[d,ids])));assert np.isfinite(error) and error<1e-4;largest=max(largest,error)
 index={(r['device'],r['seed'],r['threshold_index'],r['arm']):r for r in records};assert len(index)==len(records)==720
 deltas={d:[] for d in cohort['devices']};checked=0
 for m in models:
  d=cohort['devices'].index(m['device']);y=data['latency'][d];x=scores[d];split=cohort['splits'][m['seed']];i20,i40,ical,itest=[np.array(split[k]) for k in ['fit20','fit40','calibration20','test1024']]
  assert not(set(i40)&set(itest)) and not(set(i40)&set(data['hardware_reference_ids'])) and not(set(i20)&set(ical))
  c20,c40=affine(x,y,i20),affine(x,y,i40);assert np.max(np.abs(c20-m['coef20']))<1e-9 and np.max(np.abs(c40-m['coef40']))<1e-9
  p20=np.maximum(0,c20[0]+c20[1]*x);p40=np.maximum(0,c40[0]+c40[1]*x);q=max(0.,sorted(y[ical]-p20[ical])[18]);margin=.1*float(np.median(y[i20]));assert abs(q-m['q'])<1e-9
  thresholds=np.quantile(y[i20],[.25,.5,.75],method='linear');assert np.max(np.abs(thresholds-m['thresholds']))<1e-9
  for ti,threshold in enumerate(thresholds):
   losses={}
   for arm,pred in [('point20',p20),('point40',p40),('fixed-margin',p20+margin),('calibrated',p20+q),('reject-all',np.full(len(x),np.inf))]:
    accept=pred[itest]<=threshold;valid=y[itest]<=threshold;tp=sum(bool(a and b) for a,b in zip(accept,valid));fp=sum(bool(a and not b) for a,b in zip(accept,valid));fn=sum(bool(not a and b) for a,b in zip(accept,valid));tn=len(itest)-tp-fp-fn
    r=index[m['device'],m['seed'],ti,arm]
    for k,val in {'accepted':tp+fp,'false_accepts':fp,'false_rejects':fn,'true_accepts':tp,'true_rejects':tn,'feasible':tp+fn,'test_count':1024}.items():assert r[k]==val,(k,r)
    loss=(5*fp+fn)/1024;assert abs(loss-r['decision_loss'])<1e-12;losses[arm]=loss;checked+=1
   deltas[m['device']].append(losses['calibrated']-losses['point40'])
 means=np.array([np.mean(deltas[d]) for d in cohort['devices']]);rng=np.random.default_rng(271828);boot=means[rng.integers(0,6,size=(10000,6))].mean(axis=1)
 summary={'state':'independently_checked','policy_cells':checked,'native_numpy_gcn_controls':192,'gcn_parity_max_abs':largest,'primary_calibrated_minus_point40_loss':float(means.mean()),'paired_device_cluster_95_ci':np.quantile(boot,[.025,.975]).tolist(),'device_differences':dict(zip(cohort['devices'],means.tolist())),'scope':'released6device benchmark; no new hardware timing or full NASFLAT/HELP reproduction'}
 (folder/'independent-check.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
