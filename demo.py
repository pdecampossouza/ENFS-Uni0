"""Prequential demonstrations of the upstream and experimental candidate."""
import argparse, copy, csv, json
from pathlib import Path
import numpy as np
from sklearn.preprocessing import StandardScaler
from streams import make_stream
from inspect_rules import RuleTracker, explain, degree_change, rule_text, linguistic_terms, describe_rules
from enfs_uni0_revised import ENFS_Uni0_Revised

UPSTREAM_COMMIT='9eae7e02da05cfde64d23ad450d77bd288911f22'

def run(n=900,warmup=180,classes=2,drift='gradual',seed=42,lambda_ff=.99,max_rules=10,sim_threshold=.95,variant='revised',scenario='geometry',connective='endpoints',weighting='lofo'):
    X,y,mix,bounds=make_stream(n,warmup,classes,drift,seed,scenario)
    scaler=StandardScaler().fit(X[:warmup]); X=scaler.transform(X); cuts=linguistic_terms(X[:warmup]); names=['Sensor A','Sensor B','Noise'] if scenario=='sensors' else ['x1','x2']
    if variant=='upstream':
        from evolvingfuzzysystems.classification import ENFS_Uni0
        model=ENFS_Uni0(n_features=X.shape[1],n_classes=classes,lambda_ff=lambda_ff,sim_threshold=sim_threshold,max_rules=max_rules,random_state=seed)
    elif variant=='revised':
        model=ENFS_Uni0_Revised(X.shape[1],classes,lambda_ff=lambda_ff,max_rules=max_rules,random_state=seed,connective=connective,weighting=weighting)
    else: raise ValueError('Unknown variant')
    tracker=RuleTracker()
    model.fit(X[:warmup],y[:warmup]); tracker.observe(model,warmup)
    frozen=copy.deepcopy(model); initial=tracker.snapshot(model,warmup); snaps=[initial]; rows=[]; explanations={}; previous=initial
    sample_times={warmup,bounds[0],(bounds[0]+bounds[1])//2,n-1}
    for i in range(warmup,n):
        p=model.predict_one(X[i]); p0=frozen.predict_one(X[i])
        if i in sample_times:
            ids=tuple(tracker.previous[id(r)][1] for r in model.rules)
            e=explain(model,X[i],ids); e.update(t=i+1,true=int(y[i]),state_t=i); explanations[i+1]=e
        model.learn_one(X[i],int(y[i])); tracker.observe(model,i+1); now=tracker.snapshot(model,i+1)
        common=set(previous.ids)&set(now.ids); changes=[degree_change(previous,now,r) for r in common]
        rows.append(dict(t=i+1,y=int(y[i]),pred=p,frozen=p0,correct=int(p==y[i]),frozen_correct=int(p0==y[i]),rules=len(now.ids),mix=float(mix[i]),max_change=max(changes) if changes else float('nan'),survivors=len(common),**{f'w{j}':float(now.weights[:,j].mean()) for j in range(X.shape[1])}))
        if (i+1-warmup)%20==0 or i+1 in (*bounds,n): snaps.append(now)
        previous=now
    acc=np.array([r['correct'] for r in rows]); frozen_acc=np.array([r['frozen_correct'] for r in rows])
    summary=dict(variant=variant,scenario=scenario,n=n,warmup=warmup,classes=classes,drift=drift,seed=seed,lambda_ff=lambda_ff,max_rules=max_rules,connective=connective if variant=='revised' else 'weighted mean',weighting=weighting if variant=='revised' else 'fixed random',upstream_commit=UPSTREAM_COMMIT if variant=='upstream' else None,accuracy=float(acc.mean()),frozen_accuracy=float(frozen_acc.mean()),last_75_accuracy=float(acc[-75:].mean()),initial_rules=len(initial.ids),final_rules=len(snaps[-1].ids),mean_rules=float(np.mean([r['rules'] for r in rows])),appeared=sum(t>warmup and e=='appeared' for t,r,e in tracker.events),disappeared=sum(t>warmup and e=='disappeared' for t,r,e in tracker.events))
    return dict(X=X,y=y,mix=mix,bounds=bounds,rows=rows,snaps=snaps,summary=summary,events=tracker.events,explanations=explanations,cuts=cuts,names=names,bolasso=getattr(model,'bolasso',[]),scaling=dict(mean=scaler.mean_.tolist(),scale=scaler.scale_.tolist()))


def save(result,out):
    from plots import plot_all
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    def csvfile(name,rows,fields):
        with (out/name).open('w',newline='',encoding='utf-8') as f:
            w=csv.writer(f);w.writerow(fields);w.writerows(rows)
    rows=result['rows'];csvfile('history.csv',([r[k] for k in rows[0]] for r in rows),list(rows[0])); csvfile('events.csv',result['events'],['t','rule_id','event'])
    (out/'summary.json').write_text(json.dumps(result['summary'],indent=2)+'\n')
    (out/'local_explanations.json').write_text(json.dumps(result['explanations'],indent=2)+'\n')
    for filename,snap,threshold in [('rules_initial.txt',result['snaps'][0],0),('rules_final.txt',result['snaps'][-1],0),('rules_compact.txt',result['snaps'][-1],.2)]:
        (out/filename).write_text(rule_text(snap,threshold,cuts=result['cuts'],names=result['names']))
    (out/'rule_snapshots.json').write_text(json.dumps({'scaling':result['scaling'],'terciles':result['cuts'].tolist(),'snapshots':[{'t':s.t,'bias':s.W[0].tolist(),'rules':describe_rules(s,cuts=result['cuts'],names=result['names'])} for s in result['snaps']]},indent=2)+'\n')
    if result['bolasso']: csvfile('bolasso.csv',([r[k] for k in ('initial_index','frequency','selected')] for r in result['bolasso']),['initial_index','frequency','selected'])
    plot_all(result,out)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--variant',choices=['revised','upstream'],default='revised'); p.add_argument('--scenario',choices=['geometry','sensors'],default='sensors'); p.add_argument('--classes',type=int,choices=[2,3],default=2)
    p.add_argument('--drift',choices=['static','abrupt','gradual','recurring'],default='gradual'); p.add_argument('--seed',type=int,default=42); p.add_argument('--n',type=int,default=900); p.add_argument('--warmup',type=int,default=180); p.add_argument('--lambda-ff',type=float,default=.99); p.add_argument('--max-rules',type=int,default=10); p.add_argument('--connective',choices=['endpoints','AND','OR','MIXED'],default='endpoints'); p.add_argument('--weighting',choices=['lofo','single'],default='lofo'); p.add_argument('--out',default=None)
    a=p.parse_args(); r=run(n=a.n,warmup=a.warmup,classes=a.classes,drift=a.drift,seed=a.seed,lambda_ff=a.lambda_ff,max_rules=a.max_rules,variant=a.variant,scenario=a.scenario,connective=a.connective,weighting=a.weighting); save(r,a.out or f'example_output/{a.variant}_{a.scenario}_{a.classes}'); print(json.dumps(r['summary'],indent=2))
