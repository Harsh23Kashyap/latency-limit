from pathlib import Path
import json,numpy as np
from scipy.stats import spearmanr
ROOT=Path(__file__).resolve().parents[1]
rows=json.loads((ROOT/'results/first/records.json').read_text());models=json.loads((ROOT/'results/first/models.json').read_text());out=json.loads((ROOT/'results/first/independent-check.json').read_text());out['arm_averages']={}
for arm in ['point20','point40','fixed-margin','calibrated','reject-all']:
 r=[x for x in rows if x['arm']==arm];valid=[x['conditional_violation'] for x in r if x['conditional_violation'] is not None]
 out['arm_averages'][arm]={k:float(np.mean([x[k] for x in r])) for k in ['decision_loss','accepted','false_accepts','false_rejects']}
 out['arm_averages'][arm].update(conditional_violation_mean_over_nonempty=float(np.mean(valid)) if valid else None,empty_acceptance_cells=len(r)-len(valid),policy_cells=len(r),conditional_violation_above_10percent_cells=sum(v>.1 for v in valid))
data=np.load(ROOT/'inputs/benchmark.npz');scores=np.load(ROOT/'results/first/scores.npz')['scores'];cohort=json.loads((ROOT/'inputs/cohort.json').read_text());rhos=[]
for d in range(6):
 for s in cohort['splits']:
  idx=s['test1024'];rhos.append({'device':cohort['devices'][d],'seed':s['seed'],'unadapted_checkpoint_spearman':float(spearmanr(scores[d,idx],data['latency'][d,idx]).statistic)})
out['secondary_rank_correlations']=rhos
out['finding']='Calibrated rule reduces registered decision loss versus equal-budget point40, but a simple fixed margin has lower mean loss. Pixel2 device aggregate worsens. Acceptance falls substantially.'
out['mean_marginal_bound_coverage']=float(np.mean([m['marginal_bound_coverage'] for m in models]))
(ROOT/'results/first/summary.json').write_text(json.dumps(out,indent=2)+'\n')
