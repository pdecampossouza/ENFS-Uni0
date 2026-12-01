"""Paired educational sensitivity study; no selection on test outcomes."""
import argparse,csv,json
from pathlib import Path
from demo import run,save
import numpy as np

def main():
 p=argparse.ArgumentParser(description=__doc__); p.add_argument('--seeds',type=int,nargs='+',default=[42,0,1]); a=p.parse_args()
 out=Path('example_output'); out.mkdir(exist_ok=True); rows=[]
 for scenario,k in [('geometry',2),('geometry',3),('sensors',2)]:
  for seed in a.seeds:
   for variant in ('upstream','revised'):
    r=run(classes=k,scenario=scenario,seed=seed,variant=variant); rows.append(r['summary']); print(scenario,k,seed,variant,round(r['summary']['accuracy'],4),flush=True)
    if seed==42: save(r,out/f'{variant}_{scenario}_{k}')
 with (out/'comparison.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader();w.writerows(rows)
 paired=[]
 for scenario,k in [('geometry',2),('geometry',3),('sensors',2)]:
  b=[r for r in rows if r['scenario']==scenario and r['classes']==k]; u=np.array([next(r['accuracy'] for r in b if r['seed']==s and r['variant']=='upstream') for s in a.seeds]); v=np.array([next(r['accuracy'] for r in b if r['seed']==s and r['variant']=='revised') for s in a.seeds]); paired.append(dict(scenario=scenario,classes=k,upstream_mean=float(u.mean()),revised_mean=float(v.mean()),mean_delta=float((v-u).mean()),wins=int((v>u).sum()),ties=int((v==u).sum()),seeds=a.seeds))
 (out/'paired_summary.json').write_text(json.dumps(paired,indent=2)+'\n')
 from plots import operator_surfaces
 operator_surfaces(out/'operator_surfaces.png')
 import matplotlib.pyplot as plt
 f,ax=plt.subplots(figsize=(8.3,4.1)); x=np.arange(len(paired)); ax.bar(x-.18,[p['upstream_mean']*100 for p in paired],.36,label='Upstream',color='#8395A7');ax.bar(x+.18,[p['revised_mean']*100 for p in paired],.36,label='Revised candidate',color='#168579');ax.set(xticks=x,xticklabels=['Binary geometry','Multiclass geometry','Sensor relevance'],ylabel='Mean prequential accuracy (%)',ylim=(0,105),title=f'Paired toy streams · {len(a.seeds)} seeds');ax.legend(loc='lower right');ax.spines[['top','right']].set_visible(False);f.tight_layout(); f.savefig(out/'comparison.png',dpi=160);plt.close(f)
 print(json.dumps(paired,indent=2))
if __name__=='__main__':main()
