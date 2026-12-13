from pathlib import Path
import json,hashlib
import numpy as np
ROOT=Path(__file__).resolve().parent
for p,h in json.loads((ROOT/'EVIDENCE_SEAL.json').read_text()).items():assert hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h,p
cohort=json.loads((ROOT/'inputs/cohort.json').read_text());models=json.loads((ROOT/'results/first/models.json').read_text());measurements=np.load(ROOT/'inputs/benchmark.npz')['latency'];scores=np.load(ROOT/'results/first/scores.npz')['scores'];cases=[]
for model in models:
 d=cohort['devices'].index(model['device']);split=cohort['splits'][model['seed']];ids=split['test1024'];score=scores[d,ids];c20=model['coef20'];c40=model['coef40'];p20=np.maximum(0,c20[0]+c20[1]*score);p40=np.maximum(0,c40[0]+c40[1]*score)
 cases.append({'model':model,'points':[[i,float(y),float(a),float(b)] for i,y,a,b in zip(ids,measurements[d,ids],p20,p40)]})
out={'devices':cohort['devices'],'cases':cases,'records':json.loads((ROOT/'results/first/records.json').read_text()),'summary':json.loads((ROOT/'results/first/summary.json').read_text())}
(ROOT/'website/study.json').write_text(json.dumps(out,separators=(',',':'))+'\n')
manifest={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((ROOT/'website').iterdir()) if p.is_file()}
(ROOT/'WEBSITE_RELEASE.json').write_text(json.dumps(manifest,indent=2)+'\n')
print(len(cases),'model/corpus cases;',sum(len(c['points']) for c in cases),'source-bound point records')
