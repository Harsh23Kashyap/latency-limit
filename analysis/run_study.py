"""Frozen native checkpoint signal and equal-budget decision comparison."""
from pathlib import Path
import hashlib,json,sys
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'sources/help'))
from net import MetaLearner
from utils import normalization

def fit(score,truth,ids):
 x=np.column_stack([np.ones(len(ids)),score[ids]])
 return np.linalg.lstsq(x,truth[ids],rcond=None)[0]
def predict(score,coef):return np.maximum(0,coef[0]+coef[1]*score)
def counts(accept,truth,threshold):
 feasible=truth<=threshold
 return {'accepted':int(accept.sum()),'false_accepts':int((accept&~feasible).sum()),'false_rejects':int((~accept&feasible).sum()),'true_accepts':int((accept&feasible).sum()),'true_rejects':int((~accept&~feasible).sum()),'test_count':len(truth),'feasible':int(feasible.sum()),'decision_loss':float((5*(accept&~feasible).sum()+(~accept&feasible).sum())/len(truth)),'conditional_violation':float((accept&~feasible).sum()/accept.sum()) if accept.any() else None}
def main():
 torch.set_num_threads(2);torch.manual_seed(0)
 for p,h in json.loads((ROOT/'PROTOCOL_FREEZE.json').read_text()).items():assert hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h,p
 out=Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results/first';out.mkdir(parents=True,exist_ok=False)
 try:
  data=np.load(ROOT/'inputs/benchmark.npz');cohort=json.loads((ROOT/'inputs/cohort.json').read_text());truth=data['latency'];refs=data['hardware_reference_ids'];features=torch.from_numpy(data['features']);adj=torch.from_numpy(data['adjacency'])
  state=torch.load(ROOT/'inputs/help/data/nasbench201/checkpoint/help_max_corr.pt',weights_only=True,map_location='cpu')
  model=MetaLearner('nasbench201',True,10,100);model.load_state_dict(state['model']);model.eval()
  scores=[]
  with torch.no_grad():
   for device in range(6):
    hw=normalization(torch.tensor(truth[device,refs],dtype=torch.float32),portion=1.)
    pieces=[model((features[i:i+512],adj[i:i+512]),hw).flatten().numpy() for i in range(0,len(features),512)]
    score=np.concatenate(pieces).astype(np.float64);assert np.isfinite(score).all();scores.append(score)
    print('native forward complete:',cohort['devices'][device],flush=True)
  scores=np.array(scores);np.savez_compressed(out/'scores.npz',scores=scores)
  models=[];records=[]
  for d,device in enumerate(cohort['devices']):
   y=truth[d];score=scores[d]
   for split in cohort['splits']:
    i20,i40,ical,itest=[np.array(split[x]) for x in ['fit20','fit40','calibration20','test1024']]
    coef20=fit(score,y,i20);coef40=fit(score,y,i40);p20=predict(score,coef20);p40=predict(score,coef40)
    residuals=y[ical]-p20[ical];q=max(0.,float(np.sort(residuals)[18]));margin=.1*float(np.median(y[i20]));thresholds=np.quantile(y[i20],[.25,.5,.75],method='linear')
    models.append({'device':device,'seed':split['seed'],'coef20':coef20.tolist(),'coef40':coef40.tolist(),'q':q,'fixed_margin':margin,'thresholds':thresholds.tolist(),'calibration_residuals':residuals.tolist(),'marginal_bound_coverage':float(np.mean(y[itest]<=p20[itest]+q))})
    for ti,threshold in enumerate(thresholds):
     for arm,prediction in [('point20',p20),('point40',p40),('fixed-margin',p20+margin),('calibrated',p20+q),('reject-all',np.full(len(y),np.inf))]:
      accept=prediction[itest]<=threshold
      records.append({'device':device,'seed':split['seed'],'threshold_index':ti,'threshold_ms':float(threshold),'arm':arm,**counts(accept,y[itest],threshold)})
  (out/'models.json').write_text(json.dumps(models,indent=2)+'\n');(out/'records.json').write_text(json.dumps(records,indent=2)+'\n');(out/'terminal.json').write_text(json.dumps({'state':'completed','native_scores':list(scores.shape),'models':len(models),'policy_cells':len(records)})+'\n');print('Completed',len(records),'policy cells',flush=True)
 except Exception as e:
  (out/'failure.json').write_text(json.dumps({'type':type(e).__name__,'message':str(e)},indent=2)+'\n');raise
if __name__=='__main__':main()
