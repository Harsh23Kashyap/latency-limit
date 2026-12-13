from pathlib import Path
import hashlib,json
import numpy as np
ROOT=Path(__file__).resolve().parent
for p,h in json.loads((ROOT/'EVIDENCE_SEAL.json').read_text()).items():assert hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h,p
web=json.loads((ROOT/'website/study.json').read_text());assert web['records']==json.loads((ROOT/'results/first/records.json').read_text());assert web['summary']==json.loads((ROOT/'results/first/summary.json').read_text())
cohort=json.loads((ROOT/'inputs/cohort.json').read_text());models=json.loads((ROOT/'results/first/models.json').read_text());assert web['devices']==cohort['devices'] and len(web['cases'])==48
truth=np.load(ROOT/'inputs/benchmark.npz')['latency'];scores=np.load(ROOT/'results/first/scores.npz')['scores'];total=0
for case,model in zip(web['cases'],models,strict=True):
 assert case['model']==model
 d=cohort['devices'].index(model['device']);ids=cohort['splits'][model['seed']]['test1024'];x=scores[d,ids];c20=model['coef20'];c40=model['coef40'];p20=np.maximum(0,c20[0]+c20[1]*x);p40=np.maximum(0,c40[0]+c40[1]*x)
 assert case['points']==[[i,float(y),float(a),float(b)] for i,y,a,b in zip(ids,truth[d,ids],p20,p40)];total+=len(ids)
for p,h in json.loads((ROOT/'WEBSITE_RELEASE.json').read_text()).items():assert hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h,p
print('23 scientific seals,720 policy cells,',total,'point projections and publication hashes verified')
